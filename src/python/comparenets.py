"""Train several networks on the same saved games and compare their held-out loss.

It reads python_client_games/ and writes only to experiment_nets/compare/, so the live run's
nets/, log.npz and hidden/ stay untouched. It needs the GPU to itself: stop main and client.py.

Every net of a seed trains on the same batches, in the same order. The games used are fixed at
the first start. Start the script again to continue a stopped comparison. Delete
experiment_nets/compare/ to begin a new one.

Every parameter is a constant below. Run from src/python:

    uv run python comparenets.py
"""

import copy
import hashlib
import json
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, NamedTuple

import numpy as np
import torch
from torch import nn, optim

import candidates
import network
from lib.data.file import DataFile
from lib.data.group import DataGroup
from lib.data.position import PositionBatch
from lib.schedule import Schedule, WarmupSchedule
from lib.util import DEVICE, PIN_MEMORY
from paths import data_dir, data_path
from trainonly import TRAIN_SETTINGS, CosineSchedule, list_data_files, params_finite

# Harmless: flash attention never takes a mask, so the Chessformer uses PyTorch's
# memory-efficient attention with or without it (sdp_utils.cpp, torch 2.4.1).
warnings.filterwarnings("ignore", message=".*not compiled with flash attention")

# --- data ---------------------------------------------------------------------------
GAME_FOLDER = "python_client_games"
OUTPUT_FOLDER = "experiment_nets/compare"
MAX_POSITIONS = 10_000_000  # newest files first
TEST_FRACTION = 0.1  # last 10% of the games in each file are held out
TEST_POSITIONS = 200_704  # 98 batches of 2048, the same ones at every evaluation

# --- training -----------------------------------------------------------------------
BATCH_SIZE = 2048
EPOCHS = 2.0  # passes over the training games, for each net and seed
SEEDS = (0, 1)  # each seed has its own starting weights and batch order
EVAL_EVERY = 1000  # steps between evaluations and saves
WEIGHT_DECAY = 0.01
LR_WARMUP_STEPS = 200
LR_FINAL = 1e-5  # cosine from the net's own peak


class Candidate(NamedTuple):
    make: Callable[[], nn.Module]
    lr: float  # peak learning rate
    # Positions per backward pass: the gradients of the pieces add up to the whole batch's.
    # None = the whole batch at once, which a net with batch norm needs.
    train_piece: int | None = None


BASELINE = "ResNet (run 2)"
NETS = {
    BASELINE: Candidate(network.TrueNet, 1e-3),
    "ResNet + from-to head": Candidate(candidates.ResNetFromTo, 1e-3),
    # the paper's learning rate for this size and batch (arXiv 2605.19091, appendix A.2)
    # and pieces, because a whole batch of 2048 would need about 14 GB
    "Chessformer": Candidate(candidates.Chessformer, 5e-4, train_piece=256),
}

# --- verdict ------------------------------------------------------------------------
MIN_POLICY_GAIN = 0.02  # on every seed
WDL_TOLERANCE = 0.002  # on the mean over seeds
EPSILON = 1e-9

# --- speed test ---------------------------------------------------------------------
SPEED_BATCH = 2048  # self-play batch, as main.rs
SPEED_REPS = 40
TRAIN_REPS = 3
# Share of the free GPU memory that PyTorch may use. Without a limit, Windows moves what does
# not fit to system RAM, and training becomes many times slower without an error.
GPU_MEMORY_SHARE = 0.9


def choose_files(folder, wanted=None):
    """The newest usable data files that hold `wanted` positions, oldest first."""
    wanted = MAX_POSITIONS if wanted is None else wanted
    chosen, positions = [], 0
    for path in reversed(list_data_files(folder)):
        if positions >= wanted:
            break
        try:
            file = DataFile.open(TRAIN_SETTINGS.game, path)
        except Exception as e:
            print(f"[Warning] skipping replay file {path}: {e!r}")
            continue
        positions += len(file.positions)
        file.close()
        chosen.append(path)
    return chosen[::-1]


class GameData:
    """The training and held-out games, with batches that depend only on (seed, step)."""

    def __init__(self, paths):
        game = TRAIN_SETTINGS.game
        self.files = [DataFile.open(game, path) for path in paths]
        # the split of lib.loop.LoopBuffer.sampler: whole games, never single positions
        split = 1 - TEST_FRACTION
        self.train = DataGroup.from_files(game, self.files, 0.0, split)
        self.test = DataGroup.from_files(game, self.files, split, 1.0)
        self.test_indices = self._choose_test_indices()

    def close(self):
        for file in self.files:
            file.close()

    def _choose_test_indices(self):
        rng = np.random.default_rng(0)
        chosen = []
        for index in rng.permutation(len(self.test.positions)):
            if len(chosen) == TEST_POSITIONS:
                break
            if not self.test.positions[index].is_final:
                chosen.append(int(index))
        return chosen

    def _batch(self, positions):
        return PositionBatch(TRAIN_SETTINGS.game, positions, False, PIN_MEMORY)

    def train_batch(self, seed, step):
        rng = np.random.default_rng((seed, step))
        positions = []
        while len(positions) < BATCH_SIZE:
            index = rng.integers(len(self.train.positions))
            position = self.train.positions[index]
            if not position.is_final:  # no search result there, as in lib's sampler
                positions.append(position)
        return self._batch(positions)

    def test_batches(self):
        for start in range(0, len(self.test_indices), BATCH_SIZE):
            indices = self.test_indices[start : start + BATCH_SIZE]
            yield self._batch([self.test.positions[i] for i in indices])


class Metrics:
    """Stands in for lib's Logger: collects what TRAIN_SETTINGS logs, one entry per batch."""

    NAMES = {
        "policy": ("loss-policy", "test policy"),
        "top1": ("pol-acc", "test acc"),
        "wdl": ("loss-wdl", "test wdl"),
        "value": ("loss-value", "test value"),
    }

    def __init__(self):
        self.values = {key: [] for key in self.NAMES.values()}

    def log(self, group, name, value):
        if (group, name) in self.values:
            self.values[group, name].append(float(value))

    def mean(self, weights):
        return {
            metric: float(np.average(self.values[key], weights=weights))
            for metric, key in self.NAMES.items()
        }


def evaluate(models, data):
    """Mean metrics of every net over the whole held-out set."""
    metrics = {name: Metrics() for name in models}
    sizes = []
    with torch.no_grad():
        for batch in data.test_batches():
            sizes.append(len(batch))
            for name, model in models.items():
                model.eval()
                TRAIN_SETTINGS.evaluate_batch(model, batch, "test", metrics[name])
    return {name: m.mean(sizes) for name, m in metrics.items()}


def total_steps_for(positions):
    return max(1, math.ceil(EPOCHS * positions / BATCH_SIZE))


def make_schedule(peak, total_steps) -> Schedule:
    decay_steps = max(1, total_steps - LR_WARMUP_STEPS)
    return WarmupSchedule(LR_WARMUP_STEPS, CosineSchedule(peak, LR_FINAL, decay_steps))


def net_file(name, seed):
    slug = "".join(c if c.isalnum() else "_" for c in name)
    return f"{slug}_seed{seed}.pt"


def write_atomically(path, write):
    """A crash while writing keeps the previous file."""
    write(path + ".tmp")
    os.replace(path + ".tmp", path)


def write_json(path, content):
    def write(tmp):
        with open(tmp, "w") as f:
            json.dump(content, f, indent=1)

    write_atomically(path, write)


def save_state(path, step, models, optimisers, history):
    state = {
        "step": step,
        "models": {name: m.state_dict() for name, m in models.items()},
        "optimisers": {name: o.state_dict() for name, o in optimisers.items()},
        "history": history,
    }
    write_atomically(path, lambda tmp: torch.save(state, tmp))


def slice_batch(batch, start, end):
    part = copy.copy(batch)
    for key, value in vars(batch).items():
        if isinstance(value, torch.Tensor):
            setattr(part, key, value[start:end])
    return part


def train_step(batch, model, op, piece, log):
    """The trainer's own step, with the batch in pieces of `piece` positions if it is set."""
    size = len(batch)
    if piece is None or piece >= size:
        TRAIN_SETTINGS.train_step(batch, model, op, log)
        return

    model.train()
    op.zero_grad(set_to_none=True)
    for start in range(0, size, piece):
        part = slice_batch(batch, start, start + piece)
        loss = TRAIN_SETTINGS.evaluate_batch(model, part, "train", log)
        # every loss is a mean over positions, so weight a piece by its share of them
        (loss * len(part) / size).backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=TRAIN_SETTINGS.clip_norm)
    op.step()


def limit_gpu_memory():
    if DEVICE == "cuda":
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_SHARE * free / total)
        print(
            f"[Memory] using at most {GPU_MEMORY_SHARE * free / 1e9:.1f} GB of the GPU's "
            f"{total / 1e9:.1f} GB ({free / 1e9:.1f} GB free)"
        )


@contextmanager
def must_fit(name):
    try:
        yield
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
        raise SystemExit(
            f"[Error] {name} does not fit in the free GPU memory. Close other programs that "
            f"use the GPU, then start again.\n{e}"
        ) from e


def expected_hours(speed, positions):
    """Training time of all nets and seeds, without the evaluations."""
    samples = len(SEEDS) * total_steps_for(positions) * BATCH_SIZE
    return samples * sum(1 / s["train_samples_per_s"] for s in speed.values()) / 3600


def make_net(name, seed):
    candidate = NETS[name]
    torch.manual_seed(seed)
    model = torch.jit.script(candidate.make().to(DEVICE))
    op = optim.AdamW(model.parameters(), lr=candidate.lr, weight_decay=WEIGHT_DECAY)
    return model, op


def train_seed(seed, data, folder):
    """Train every net on the batches of `seed`. Returns each net's evaluations."""
    total_steps = total_steps_for(len(data.train.positions))
    models, optimisers, schedules = {}, {}, {}
    for name, candidate in NETS.items():
        models[name], optimisers[name] = make_net(name, seed)
        schedules[name] = make_schedule(candidate.lr, total_steps)
    history = {name: [] for name in NETS}
    first_step = 0

    state_path = os.path.join(folder, f"state_{seed}.pt")
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location=DEVICE, weights_only=True)
        first_step, history = state["step"], state["history"]
        for name in NETS:
            models[name].load_state_dict(state["models"][name])
            optimisers[name].load_state_dict(state["optimisers"][name])
        print(f"[Seed {seed}] continuing at step {first_step}/{total_steps}")

    no_log = Metrics()
    start_time = time.perf_counter()
    # one thread reads the next batch while the nets train on the current one
    with ThreadPoolExecutor(max_workers=1) as reader:
        upcoming = None
        if first_step < total_steps:
            upcoming = reader.submit(data.train_batch, seed, first_step)
        for step in range(first_step, total_steps):
            batch = upcoming.result()
            done = step + 1
            if done < total_steps:
                upcoming = reader.submit(data.train_batch, seed, done)

            for name, model in models.items():
                for group in optimisers[name].param_groups:
                    group["lr"] = schedules[name](step)
                with must_fit(name):
                    piece = NETS[name].train_piece
                    train_step(batch, model, optimisers[name], piece, no_log)

            if done % EVAL_EVERY and done != total_steps:
                continue

            broken = [name for name, m in models.items() if not params_finite(m)]
            if broken:
                raise SystemExit(
                    f"[Error] seed {seed}, step {done}: {', '.join(broken)} has non-finite "
                    f"weights. Lower its learning rate in NETS, then delete {folder}."
                )
            for name, result in evaluate(models, data).items():
                history[name].append({"step": done, **result})
            save_state(state_path, done, models, optimisers, history)

            per_step = (time.perf_counter() - start_time) / (done - first_step)
            left = (total_steps - done) * per_step / 3600
            print(f"[Seed {seed}] step {done}/{total_steps}, about {left:.1f} h left")
            for name in NETS:
                h = history[name][-1]
                print(
                    f"    {name:24s} policy {h['policy']:.4f}  top-1 {h['top1']:.4f}  "
                    f"wdl {h['wdl']:.4f}"
                )

    for name, model in models.items():
        model.eval()
        write_atomically(
            os.path.join(folder, net_file(name, seed)),
            lambda tmp, model=model: torch.jit.save(model, tmp),
        )
    return history


def synchronise():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def measure_speed(data):
    """Self-play evals/s (half precision, as main runs it) and training samples/s of each net.

    Runs first, with every net and optimiser loaded as in training, so a net that does not fit
    in GPU memory stops the script within minutes.
    """
    nets = {name: make_net(name, seed=0) for name in NETS}
    batch = data.train_batch(seed=0, step=0)
    no_log = Metrics()
    for name, (model, op) in nets.items():  # the first steps compile and allocate
        with must_fit(name):
            for _ in range(TRAIN_REPS):
                train_step(batch, model, op, NETS[name].train_piece, no_log)

    speed = {}
    for name, (model, op) in nets.items():
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with must_fit(name):
            synchronise()
            start = time.perf_counter()
            for _ in range(TRAIN_REPS):
                train_step(batch, model, op, NETS[name].train_piece, no_log)
            synchronise()
            samples = len(batch) * TRAIN_REPS / (time.perf_counter() - start)

            model.eval()
            x = torch.rand(SPEED_BATCH, 21, 8, 8, device=DEVICE)
            with (
                torch.no_grad(),
                torch.autocast("cuda", torch.float16, enabled=DEVICE == "cuda"),
            ):
                for _ in range(10):
                    model(x)
                synchronise()
                start = time.perf_counter()
                for _ in range(SPEED_REPS):
                    model(x)
                synchronise()
            evals = SPEED_BATCH * SPEED_REPS / (time.perf_counter() - start)
        speed[name] = {"evals_per_s": evals, "train_samples_per_s": samples}
        line = f"[Speed] {name:24s} {evals:9,.0f} evals/s  {samples:8,.0f} trained/s"
        if DEVICE == "cuda":
            line += f"  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
        print(line)
    return speed


def passes(new, base):
    """Whether a net beats the baseline, from the final metrics of each seed."""
    gains = [b["policy"] - n["policy"] for n, b in zip(new, base)]
    wdl = np.mean([n["wdl"] - b["wdl"] for n, b in zip(new, base)])
    return bool(
        min(gains) >= MIN_POLICY_GAIN - EPSILON and wdl <= WDL_TOLERANCE + EPSILON
    )


def print_results(results):
    seeds = results["seeds"]
    final = {name: [seed[name][-1] for seed in seeds.values()] for name in NETS}
    speed = {name: s["evals_per_s"] for name, s in results["speed"].items()}
    print(f"\nHeld-out results, mean of {len(seeds)} seed(s):")
    print(
        f"{'net':24s} {'policy':>7s} {'top-1':>7s} {'wdl':>7s} {'speed':>6s}  verdict"
    )
    for name, runs in final.items():
        policy, top1, wdl = (
            np.mean([r[metric] for r in runs]) for metric in ("policy", "top1", "wdl")
        )
        verdict = "baseline"
        if name != BASELINE:
            verdict = "PASS" if passes(runs, final[BASELINE]) else "no gain"
        print(
            f"{name:24s} {policy:7.4f} {top1:7.4f} {wdl:7.4f} "
            f"{speed[name] / speed[BASELINE]:5.2f}x  {verdict}"
        )


def shapes_hash(net):
    """Changes when a parameter or buffer is added, removed or resized."""
    shapes = [(key, tuple(value.shape)) for key, value in net.state_dict().items()]
    return hashlib.sha256(repr(shapes).encode()).hexdigest()


def load_plan(folder, games):
    """The settings and games of this comparison, fixed at its first start."""
    made = {name: candidate.make() for name, candidate in NETS.items()}
    for name, net in made.items():
        has_batch_norm = any(isinstance(m, nn.BatchNorm2d) for m in net.modules())
        if has_batch_norm and NETS[name].train_piece is not None:
            raise SystemExit(
                f"[Error] {name} has batch norm, so train_piece would change its training."
            )
    settings = {
        "max_positions": MAX_POSITIONS,
        "test_fraction": TEST_FRACTION,
        "test_positions": TEST_POSITIONS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seeds": list(SEEDS),
        "eval_every": EVAL_EVERY,
        "weight_decay": WEIGHT_DECAY,
        "lr_warmup_steps": LR_WARMUP_STEPS,
        "lr_final": LR_FINAL,
        "losses": {
            key: value
            for key, value in vars(TRAIN_SETTINGS).items()
            if isinstance(value, (bool, int, float))
        },
        "nets": {
            name: {"lr": candidate.lr, "shapes": shapes_hash(made[name])}
            for name, candidate in NETS.items()
        },
    }
    return open_plan(folder, games, settings)


def open_plan(folder, games, settings):
    """The game files for `settings`, chosen and saved in `folder` at the first start."""
    path = os.path.join(folder, "plan.json")
    if not os.path.exists(path):
        found = choose_files(games) if os.path.isdir(games) else []
        files = [os.path.basename(p) for p in found]
        if not files:
            raise SystemExit(f"[Error] no usable data files in {games}.")
        write_json(path, {"settings": settings, "files": files})

    with open(path) as f:
        plan = json.load(f)
    if plan["settings"] != settings:
        raise SystemExit(
            f"[Error] the settings changed since this comparison began. Restore them, or "
            f"delete {folder} to begin a new one."
        )
    paths = [os.path.join(games, name) for name in plan["files"]]
    usable = set(list_data_files(games))
    missing = [os.path.basename(p) for p in paths if p not in usable]
    if missing:
        raise SystemExit(
            f"[Error] {len(missing)} data files of this comparison are gone: "
            f"{', '.join(missing[:5])}. Restore them, or delete {folder}."
        )
    return paths


def main():
    folder = data_dir(OUTPUT_FOLDER)
    if DEVICE != "cuda":
        print(
            "[Warning] no GPU found: this will be very slow, and the speeds mean nothing."
        )

    limit_gpu_memory()
    data = GameData(load_plan(folder, data_path(GAME_FOLDER)))
    try:
        print(
            f"[Data] {len(data.files)} files, {len(data.train.positions):,} training and "
            f"{len(data.test_indices):,} held-out positions"
        )
        results_path = os.path.join(folder, "results.json")
        results = {"speed": None, "seeds": {}}
        if os.path.exists(results_path):
            with open(results_path) as f:
                results = json.load(f)
        if results["speed"] is None:
            results["speed"] = measure_speed(data)
            write_json(results_path, results)
            hours = expected_hours(results["speed"], len(data.train.positions))
            print(f"[Speed] about {hours:.1f} h of training for {len(SEEDS)} seed(s)")
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

        for seed in SEEDS:
            if str(seed) in results["seeds"]:
                continue
            results["seeds"][str(seed)] = train_seed(seed, data, folder)
            write_json(results_path, results)
            state_path = os.path.join(folder, f"state_{seed}.pt")
            if os.path.exists(state_path):
                os.remove(state_path)
        print_results(results)
    finally:
        data.close()


if __name__ == "__main__":
    main()
