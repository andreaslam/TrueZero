"""Train a brand-new net on the saved self-play games, without any self-play.

Offline (supervised) training on a fixed replay buffer built from
python_client_games/. It does not talk to the server and does not touch the
live run's nets/, log.npz or hidden/trainer_state.pt.

Every parameter is a constant below. A run is a fixed number of optimiser
steps (EPOCHS passes over the training split) under a learning-rate schedule.
Every STEPS_PER_ROUND steps it evaluates on the held-out games, saves the log,
a TorchScript snapshot experiment_nets/tz_test_<round>.pt and a checkpoint of
the weights, optimiser and schedule position. Starting the script again
resumes from that checkpoint; delete it to start a new run.

Run from src/python:

    uv run python trainonly.py
"""

import io
import math
import os
import re
import time

import network as network
import torch
from lib.data.file import DataFile
from lib.games import Game
from lib.logger import Logger
from lib.loop import LoopBuffer
from lib.schedule import FixedSchedule, Schedule, WarmupSchedule
from lib.train import ScalarTarget, TrainSettings
from paths import data_dir, data_path
from torch import optim

# --- data ---------------------------------------------------------------------------
GAME_FOLDER = "python_client_games"
BUFFER_SIZE = 1_500_000  # positions kept (newest files win), as client.py
BATCH_SIZE = 2048
TEST_FRACTION = 0.1  # last 10% of the games in each file are held out

# --- length of a run ----------------------------------------------------------------
# Passes over the training split. Sets the total number of optimiser steps, which
# the cosine and step schedules need. Fixed when the run starts (saved in the
# checkpoint), so files added later do not stretch a running schedule.
EPOCHS = 4.0
STEPS_PER_ROUND = 12  # optimiser steps between evaluations, snapshots and checkpoints

# --- optimiser and learning-rate schedule -------------------------------------------
WEIGHT_DECAY = 0.01
LR_SCHEDULE = "cosine"  # "cosine", "step" or "constant"; all after a linear warm-up
LR_PEAK = 1e-3  # reached at the end of the warm-up
LR_FINAL = 1e-5  # cosine: value at the last step
LR_WARMUP_STEPS = 200  # linear 0 -> LR_PEAK (lib.schedule.WarmupSchedule)
LR_STEP_DROPS = (0.5, 0.75)  # step: fractions of the run at which the LR drops...
LR_STEP_FACTOR = 0.1  # ...by this factor each time

# --- files --------------------------------------------------------------------------
NETS_FOLDER = "experiment_nets"
CHECKPOINT_PATH = data_path("experiment_nets/trainonly_state.pt")
CHECKPOINT_VERSION = 1
LOG_EXPERIMENT_PATH = data_path("log_experiment.npz")

TRAIN_SETTINGS = TrainSettings(
    game=Game.find("chess"),
    scalar_target=ScalarTarget.Final,
    value_weight=1.0,
    wdl_weight=1.0,
    moves_left_weight=0.1,
    moves_left_delta=0.1,
    policy_weight=1,
    sim_weight=0.0,
    train_in_eval_mode=False,
    clip_norm=5.0,
    mask_policy=True,
)


class CosineSchedule(Schedule):
    """Half-cosine from `initial` at step 0 to `final` at `steps`, then `final`."""

    def __init__(self, initial: float, final: float, steps: int):
        assert steps > 0
        self.initial = initial
        self.final = final
        self.steps = steps

    def __call__(self, bi: int) -> float:
        t = min(max(bi / self.steps, 0.0), 1.0)
        return self.final + 0.5 * (self.initial - self.final) * (
            1 + math.cos(math.pi * t)
        )


def make_schedule(kind: str, total_steps: int) -> Schedule:
    """The learning rate at optimiser step `bi` (from 0) of a run of `total_steps`.

    A linear warm-up of LR_WARMUP_STEPS to LR_PEAK, then `kind` over the rest.
    """
    decay_steps = max(1, total_steps - LR_WARMUP_STEPS)

    if kind == "cosine":
        inner = CosineSchedule(LR_PEAK, LR_FINAL, decay_steps)
    elif kind == "step":
        thresholds = [round(f * decay_steps) for f in LR_STEP_DROPS]
        periods = [b - a for a, b in zip([0] + thresholds, thresholds)]
        values = [LR_PEAK * LR_STEP_FACTOR**i for i in range(len(thresholds) + 1)]
        inner = FixedSchedule(values, periods)
    elif kind == "constant":
        inner = FixedSchedule([LR_PEAK], [])
    else:
        raise ValueError(f"unknown LR_SCHEDULE {kind!r}")

    return WarmupSchedule(LR_WARMUP_STEPS, inner)


def total_steps_for(position_count: int) -> int:
    """Optimiser steps for EPOCHS passes over the training split of the buffer."""
    samples = EPOCHS * position_count * (1 - TEST_FRACTION)
    # the epsilon stops float noise (900.0000001) from adding a step
    return max(1, math.ceil(samples / BATCH_SIZE - 1e-9))


def create_optimizer(model):
    # lr is overwritten by the schedule before every step
    return optim.AdamW(params=model.parameters(), lr=LR_PEAK, weight_decay=WEIGHT_DECAY)


def list_data_files(folder: str):
    """Data file paths without extension, oldest first.

    Only files with all of .bin, .json and .off count. client.py names files
    temp_games_<time_ns>, so the number orders them; LoopBuffer evicts the
    first files once BUFFER_SIZE is exceeded, so the order decides which are kept.
    """
    exts = (".bin", ".json", ".off")
    names = set(os.listdir(folder))
    stems = {os.path.splitext(n)[0] for n in names if n.endswith(exts)}
    complete = [s for s in stems if all(s + e in names for e in exts)]

    def age(stem):
        m = re.search(r"(\d+)$", stem)
        return (int(m.group(1)) if m else -1, stem)

    return [os.path.join(folder, s) for s in sorted(complete, key=age)]


def params_finite(model) -> bool:
    return all(torch.isfinite(p).all().item() for p in model.parameters())


def run_steps(model, op, schedule, next_batch, train_step, logger, start, stop):
    """Run optimiser steps start..stop-1, setting the LR from `schedule` before
    each one. Returns `stop`, the number of steps done."""
    for bi in range(start, stop):
        logger.start_batch()
        lr = schedule(bi)
        for group in op.param_groups:
            group["lr"] = lr
        logger.log("schedule", "lr", lr)
        train_step(next_batch(), model, op, logger)
    return stop


def save_checkpoint(path, model, op, step, total_steps) -> bool:
    """Atomically save weights, optimiser and schedule position.

    Written in memory, then to `path`.tmp (fsync) and renamed over `path`, so a
    crash or a dropped network share mid-write keeps the previous checkpoint.
    Returns False, and keeps the previous checkpoint, on an I/O error.
    """
    tmp_path = path + ".tmp"

    buffer = io.BytesIO()
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "step": step,
            "total_steps": total_steps,
            # for reference only: the schedule is rebuilt from the constants
            "schedule": {
                "kind": LR_SCHEDULE,
                "peak": LR_PEAK,
                "final": LR_FINAL,
                "warmup_steps": LR_WARMUP_STEPS,
                "step_drops": list(LR_STEP_DROPS),
                "step_factor": LR_STEP_FACTOR,
            },
            "model": model.state_dict(),
            "optimizer": op.state_dict(),
        },
        buffer,
    )

    try:
        with open(tmp_path, "wb") as f:
            f.write(buffer.getvalue())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError as e:
        print(f"[Warning] failed to save checkpoint {path}: {e!r}")
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return False

    return True


def load_checkpoint(path, model, op, device):
    """Restore a checkpoint saved by save_checkpoint into `model` and `op`.

    Returns (step, total_steps), or None, leaving `model` and `op` untouched, if
    there is no usable checkpoint (missing, unreadable, other version or other
    architecture). WEIGHT_DECAY is applied again after loading, so changing the
    constant takes effect on resume (the LR is set by the schedule every step).
    """
    if not os.path.exists(path):
        return None

    try:
        state = torch.load(path, map_location=device, weights_only=True)

        if state.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported version {state.get('version')!r}")

        current = model.state_dict()
        saved = state["model"]
        if set(saved) != set(current) or any(
            saved[k].shape != current[k].shape for k in current
        ):
            raise ValueError("saved weights do not match the network architecture")

        step, total_steps = int(state["step"]), int(state["total_steps"])

        # the optimiser first: it checks the parameter groups before it changes anything
        op.load_state_dict(state["optimizer"])
        model.load_state_dict(saved)
    except Exception as e:
        print(f"[Warning] ignoring checkpoint {path}: {e!r}")
        return None

    for group in op.param_groups:
        group["weight_decay"] = WEIGHT_DECAY

    return step, total_steps


def save_net(model, path):
    """TorchScript snapshot, written to a temporary file and renamed into place."""
    tmp_path = path + ".tmp"
    model.eval()
    try:
        with torch.no_grad():
            torch.jit.save(model, tmp_path)
        os.replace(tmp_path, path)
    except OSError as e:
        print(f"[Warning] failed to save {path}: {e!r}")


def load_log(step):
    """The experiment log of a resumed run, or a new one if it is unusable."""
    try:
        log = Logger.load(LOG_EXPERIMENT_PATH)
    except Exception as e:
        print(f"[Warning] starting a new {LOG_EXPERIMENT_PATH}: {e!r}")
        return Logger()
    if int(log.curr_batch) + 1 != step:
        print(
            f"[Warning] {LOG_EXPERIMENT_PATH} has {int(log.curr_batch) + 1} batches "
            f"but the checkpoint is at step {step}; the log's x-axis will be offset."
        )
    return log


def load_buffer(game):
    folder = data_dir(GAME_FOLDER)
    loopbuf = LoopBuffer(
        game, target_positions=BUFFER_SIZE, test_fraction=TEST_FRACTION
    )
    for path in list_data_files(folder):
        try:
            loopbuf.append(None, DataFile.open(game, path))
        except Exception as e:
            print(f"[Warning] skipping replay file {path}: {e!r}")
    return folder, loopbuf


def evaluate(model, test_sampler, last_gen_test_sampler, log):
    model.eval()
    with torch.no_grad():
        TRAIN_SETTINGS.evaluate_batch(
            network=model,
            batch=test_sampler.next_batch(),
            log_prefix="test",
            logger=log,
        )
        TRAIN_SETTINGS.evaluate_batch(
            network=model,
            batch=last_gen_test_sampler.next_batch(),
            log_prefix="last gen test",
            logger=log,
        )


def main():
    folder, loopbuf = load_buffer(TRAIN_SETTINGS.game)
    try:
        if loopbuf.position_count == 0:
            print(f"[Error] no usable data files in {folder}; nothing to train on.")
            return
        print(f"[Data] {len(loopbuf.files)} files, {loopbuf.position_count} positions")
        train(loopbuf)
    finally:
        for file in loopbuf.files:
            file.close()


def train(loopbuf):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir(NETS_FOLDER)
    model = torch.jit.script(network.TrueNet().to(device))
    op = create_optimizer(model)

    resumed = load_checkpoint(CHECKPOINT_PATH, model, op, device)
    if resumed is None:
        step, total_steps = 0, total_steps_for(loopbuf.position_count)
        log = Logger()
        save_net(model, data_path(f"{NETS_FOLDER}/tz_test_0.pt"))
        print(f"[Training] new run of {total_steps} steps ({EPOCHS} epochs)")
    else:
        step, total_steps = resumed
        log = load_log(step)
        print(f"[Training] resumed {CHECKPOINT_PATH} at step {step}/{total_steps}")

    schedule = make_schedule(LR_SCHEDULE, total_steps)

    def sampler(only_last_gen, test):
        return loopbuf.sampler(
            batch_size=BATCH_SIZE,
            unroll_steps=None,
            include_final=False,
            random_symmetries=False,
            only_last_gen=only_last_gen,
            test=test,
        )

    train_sampler = sampler(only_last_gen=False, test=False)
    test_sampler = sampler(only_last_gen=False, test=True)
    last_gen_test_sampler = sampler(only_last_gen=True, test=True)

    try:
        while step < total_steps:
            start_time = time.perf_counter()
            step = run_steps(
                model,
                op,
                schedule,
                train_sampler.next_batch,
                TRAIN_SETTINGS.train_step,
                log,
                start=step,
                stop=min(step + STEPS_PER_ROUND, total_steps),
            )

            # never checkpoint a diverged net: the last checkpoint stays resumable
            if not params_finite(model):
                print(
                    f"[Error] non-finite weights at step {step}; stopping without "
                    f"saving. Lower LR_PEAK, then restart to resume from the last "
                    f"checkpoint."
                )
                return

            evaluate(model, test_sampler, last_gen_test_sampler, log)

            try:
                log.save(LOG_EXPERIMENT_PATH)
            except Exception as e:
                print(f"[Warning] failed to save {LOG_EXPERIMENT_PATH}: {e!r}")
            round_index = math.ceil(step / STEPS_PER_ROUND)
            save_net(model, data_path(f"{NETS_FOLDER}/tz_test_{round_index}.pt"))
            save_checkpoint(CHECKPOINT_PATH, model, op, step, total_steps)

            print(
                f"[Training] step {step}/{total_steps}, lr {schedule(step - 1):.2e}, "
                f"{(time.perf_counter() - start_time):.1f}s"
            )
    finally:
        train_sampler.close()
        test_sampler.close()
        last_gen_test_sampler.close()

    print(f"[Training] finished {total_steps} steps.")


if __name__ == "__main__":
    main()
