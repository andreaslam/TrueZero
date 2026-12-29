"""Test whether training more on each self-play position makes a stronger net.

It continues one run 2 net on the newest saved games and keeps a net for each number of uses per
position. It reads python_client_games/ and writes only to experiment_nets/reuse/, so the live
run's nets/, log.npz and hidden/ stay untouched. It needs the GPU to itself.

1. Copy the start net to experiment_nets/reuse_start.pt. Start the script without it to see which
   net to take: it must be older than the games, or the net has already trained on them.
2. Run from src/python:

    uv run python reusetest.py

3. Rank the nets, from src/rust:

    cargo run --release --bin folderenginetest -- experiment_nets/reuse/nets

4. Run step 2 again. It trains nothing and prints the Elo gains next to the losses.

A setting is a prefix of the longer ones, so one training run gives them all. A second, short run
uses the samples of the first setting in small batches: more steps, no more samples.

Start the script again to continue a stopped test. Delete experiment_nets/reuse/ to begin a new
one. Every parameter is a constant below; the learning rate, weight decay and weight average are
those of client.py.
"""

import csv
import glob
import hashlib
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import client
import comparenets
import numpy as np
import torch
from comparenets import GameData, Metrics, write_atomically, write_json
from lib.util import DEVICE
from paths import data_dir, data_path
from trainonly import TRAIN_SETTINGS, params_finite

# --- files (the games, their number and the held-out split are those of comparenets.py) ----
START_NET = "experiment_nets/reuse_start.pt"
OUTPUT_FOLDER = "experiment_nets/reuse"

# --- training -------------------------------------------------------------------------------
# Training samples per generated position. Run 2 uses 0.29; run 1 used about 2.
USES = (0.29, 0.6, 1.2, 2.0)
SEEDS = (0, 1)  # each seed has its own batches
BATCH_SIZE = 4096  # run 2's; halved until a step fits in the GPU's memory
SMALL_BATCH_DIVISOR = (
    4  # the small-batch run repeats USES[0] with batches this much smaller
)
MEMORY_FRACTION = (
    0.85  # above this, Windows moves GPU memory to the much slower shared RAM
)
EVAL_EVERY = 500  # blocks of BATCH_SIZE samples between evaluations and saves
# Losses on training games too: a gap to the held-out games that grows with use is overfitting.
TRAIN_CHECK_POSITIONS = 51_200

# --- verdict --------------------------------------------------------------------------------
MIN_ELO_GAIN = 30  # over USES[0], on every seed
LOSS_TOLERANCE = 0.002  # held-out WDL and value loss, on the mean over seeds
EPSILON = 1e-9

START = "start"


def use_label(uses):
    return f"{uses} uses"


def small_batch_label():
    return f"{use_label(USES[0])}, small batch"


def net_name(label, seed):
    return "start.pt" if label == START else comparenets.net_file(label, seed)


def blocks_for(uses, positions):
    """Blocks of BATCH_SIZE samples that use each of `positions` positions `uses` times."""
    return max(1, round(uses * positions / BATCH_SIZE))


def gpu_memory():
    return torch.cuda.get_device_properties(DEVICE).total_memory


def pick_batch(model):
    """BATCH_SIZE, halved until a training step fits in the GPU's memory."""
    if DEVICE != "cuda":
        return BATCH_SIZE
    batch = BATCH_SIZE
    while batch >= SMALL_BATCH_DIVISOR:
        try:
            if (
                client.probe_batch(model, batch, DEVICE)
                <= MEMORY_FRACTION * gpu_memory()
            ):
                return batch
        except torch.cuda.OutOfMemoryError:
            pass
        batch //= 2
    raise SystemExit("[Error] not enough GPU memory for any batch size.")


class ReuseData(GameData):
    def block(self, seed, index, batch):
        """BATCH_SIZE training samples that depend only on (seed, index), as batches."""
        rng = np.random.default_rng((seed, index))
        positions = self._draw(rng, BATCH_SIZE)
        return [
            self._batch(positions[i : i + batch]) for i in range(0, BATCH_SIZE, batch)
        ]

    def train_check_batches(self):
        """The same training positions at every evaluation."""
        positions = self._draw(np.random.default_rng(0), TRAIN_CHECK_POSITIONS)
        for i in range(0, len(positions), comparenets.BATCH_SIZE):
            yield self._batch(positions[i : i + comparenets.BATCH_SIZE])

    def _draw(self, rng, count):
        positions = []
        while len(positions) < count:
            position = self.train.positions[rng.integers(len(self.train.positions))]
            if not position.is_final:  # no search result there, as in lib's sampler
                positions.append(position)
        return positions

    def generated_positions(self):
        """Training and held-out positions: what the live run counts its samples against."""
        return len(self.train.positions) + len(self.test.positions)


def evaluate(model, data):
    model.eval()
    result = {}
    for split, batches in (
        ("held_out", data.test_batches()),
        ("training", data.train_check_batches()),
    ):
        metrics, sizes = Metrics(), []
        with torch.no_grad():
            for batch in batches:
                sizes.append(len(batch))
                TRAIN_SETTINGS.evaluate_batch(model, batch, "test", metrics)
        result[split] = metrics.mean(sizes)
    return result


def save_net(path, model):
    write_atomically(path, lambda tmp: torch.jit.save(model, tmp))


def save_state(path, state):
    write_atomically(path, lambda tmp: torch.save(state, tmp))


def load_start_net():
    return torch.jit.load(data_path(START_NET), map_location=DEVICE)


def train_run(name, seed, batch, labels, data, folder):
    """Train the start net and keep its weight average at each block count in `labels`.

    Returns the losses of each label.
    """
    model = load_start_net()
    op = client.create_optimizer(model)
    ema = client.make_ema(model)
    done_blocks, losses = 0, {}
    total = max(labels)

    state_path = os.path.join(folder, "state.pt")
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location=DEVICE, weights_only=True)
        if state["run"] == [name, seed]:
            done_blocks, losses = state["blocks"], state["losses"]
            model.load_state_dict(state["model"])
            op.load_state_dict(state["optimiser"])
            ema.load_state_dict(state["ema"])
            print(f"[{name}, seed {seed}] continuing at block {done_blocks}/{total}")

    no_log = Metrics()
    first, start_time = done_blocks, time.perf_counter()
    # one thread reads the next block while the net trains on the current one
    with ThreadPoolExecutor(max_workers=1) as reader:
        upcoming = None
        if done_blocks < total:
            upcoming = reader.submit(data.block, seed, done_blocks, batch)
        while done_blocks < total:
            batches = upcoming.result()
            done_blocks += 1
            if done_blocks < total:
                upcoming = reader.submit(data.block, seed, done_blocks, batch)

            for b in batches:
                client.apply_hyperparameters(op, len(b))
                TRAIN_SETTINGS.train_step(b, model, op, no_log)
                ema.update(model, ref_steps=len(b) / client.BATCH_SIZE)

            if done_blocks % EVAL_EVERY and done_blocks not in labels:
                continue
            if not params_finite(model):
                raise SystemExit(
                    f"[Error] {name}, seed {seed}: non-finite weights at block {done_blocks}."
                )
            with ema.applied(model):
                result = evaluate(model, data)
                if done_blocks in labels:
                    label = labels[done_blocks]
                    losses[label] = result
                    path = os.path.join(folder, "nets", net_name(label, seed))
                    save_net(path, model)
            save_state(
                state_path,
                {
                    "run": [name, seed],
                    "blocks": done_blocks,
                    "losses": losses,
                    "model": model.state_dict(),
                    "optimiser": op.state_dict(),
                    "ema": ema.state_dict(),
                },
            )
            per_block = (time.perf_counter() - start_time) / (done_blocks - first)
            held_out, training = result["held_out"], result["training"]
            print(
                f"[{name}, seed {seed}] block {done_blocks}/{total}, about "
                f"{(total - done_blocks) * per_block / 3600:.1f} h left in this run: "
                f"policy {held_out['policy']:.4f}  wdl {held_out['wdl']:.4f} "
                f"(training games {training['wdl']:.4f})  value {held_out['value']:.4f} "
                f"(training games {training['value']:.4f})"
            )
    return losses


def elo_gains(nets, label):
    """Elo over USES[0] for each seed, from folderenginetest's newest ranking; None if absent."""
    rankings = glob.glob(os.path.join(glob.escape(nets), "elo_ranking_*.csv"))
    elo = {}
    if rankings:
        with open(max(rankings, key=os.path.getmtime), newline="") as f:
            elo = {row["net"]: float(row["elo"]) for row in csv.DictReader(f)}
    gains = []
    for seed in SEEDS:
        new, base = (elo.get(net_name(x, seed)) for x in (label, use_label(USES[0])))
        gains.append(None if new is None or base is None else new - base)
    return gains


def verdict(new, base, gains):
    """The result of a setting against USES[0], from the losses and Elo gain of each seed."""
    if None in gains:
        return "no Elo yet"
    if min(gains) < MIN_ELO_GAIN - EPSILON:
        return "no gain"
    for metric in ("wdl", "value"):
        worse = np.mean(
            [n["held_out"][metric] - b["held_out"][metric] for n, b in zip(new, base)]
        )
        if worse > LOSS_TOLERANCE + EPSILON:
            return "value overfits"
    return "PASS"


def print_results(results, nets):
    base_label = use_label(USES[0])
    seeds = [results["seeds"][str(seed)] for seed in SEEDS]
    runs = {START: [results["start"]] * len(SEEDS)}
    for label in [use_label(u) for u in USES] + [small_batch_label()]:
        runs[label] = [seed[label] for seed in seeds]

    print(
        f"\nMean of {len(SEEDS)} seed(s), held-out games. "
        f"Gap: held-out loss minus training-game loss. Elo: gain over {base_label}, per seed."
    )
    print(
        f"{'setting':24s} {'policy':>7s} {'top-1':>7s} {'wdl':>7s} {'gap':>7s} "
        f"{'value':>7s} {'gap':>7s}  Elo"
    )
    for label, losses in runs.items():

        def mean(split, metric, losses=losses):
            return np.mean([x[split][metric] for x in losses])

        columns = [mean("held_out", "policy"), mean("held_out", "top1")]
        for metric in ("wdl", "value"):
            held_out = mean("held_out", metric)
            columns += [held_out, held_out - mean("training", metric)]
        gains = elo_gains(nets, label)
        elo = " ".join("     -" if g is None else f"{g:+6.0f}" for g in gains)
        end = "baseline" if label == base_label else ""
        if label not in (START, base_label):
            end = verdict(losses, runs[base_label], gains)
        print(f"{label:24s} {' '.join(f'{c:7.4f}' for c in columns)} {elo}  {end}")
    if None in elo_gains(nets, use_label(USES[-1])):
        print(
            "\nNext, from src/rust: cargo run --release --bin folderenginetest -- "
            f"{OUTPUT_FOLDER}/nets\nThen run this script again for the Elo."
        )


def check_start_net(games):
    if os.path.exists(data_path(START_NET)):
        return
    plan_path = data_path(f"{OUTPUT_FOLDER}/plan.json")
    if os.path.exists(plan_path):
        with open(plan_path) as f:
            files = json.load(f)["files"]
    else:
        files = comparenets.choose_files(games) if os.path.isdir(games) else []
    if not files:
        raise SystemExit(f"[Error] no usable data files in {games}.")
    # client.py names a file temp_games_<time_ns> when it arrives
    oldest = int(re.search(r"(\d+)$", files[0]).group(1)) / 1e9
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(oldest))
    raise SystemExit(
        f"[Error] {START_NET} is missing. Copy run 2's newest net (nets/tz_N.pt) saved "
        f"before {when} to that path. A later net has already trained on these games."
    )


def current_settings():
    """What must not change between starts of one test."""
    weights = hashlib.sha256()
    for key, value in load_start_net().state_dict().items():
        weights.update(key.encode() + value.cpu().numpy().tobytes())
    return {
        "start_net": weights.hexdigest(),
        "uses": list(USES),
        "seeds": list(SEEDS),
        "batch_size": BATCH_SIZE,
        "small_batch_divisor": SMALL_BATCH_DIVISOR,
        "eval_every": EVAL_EVERY,
        "train_check_positions": TRAIN_CHECK_POSITIONS,
        "max_positions": comparenets.MAX_POSITIONS,
        "test_fraction": comparenets.TEST_FRACTION,
        "test_positions": comparenets.TEST_POSITIONS,
        "reference_batch": client.BATCH_SIZE,
        "lr_peak": client.LR_PEAK,
        "lr_warmup_steps": client.LR_WARMUP_STEPS,
        "lr_drop_steps": list(client.LR_DROP_STEPS),
        "lr_drop_factor": client.LR_DROP_FACTOR,
        "weight_decay": client.WEIGHT_DECAY,
        "ema_decay": client.EMA_DECAY,
        "scalar_target": TRAIN_SETTINGS.scalar_target.final,
        "losses": {
            key: value
            for key, value in vars(TRAIN_SETTINGS).items()
            if isinstance(value, (bool, int, float))
        },
    }


def main():
    games = data_path(comparenets.GAME_FOLDER)
    check_start_net(games)
    folder = data_dir(OUTPUT_FOLDER)
    nets = data_dir(f"{OUTPUT_FOLDER}/nets")
    if DEVICE != "cuda":
        print("[Warning] no GPU found: this will be very slow.")

    settings = current_settings()
    results_path = os.path.join(folder, "results.json")
    results = None
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        if results["finished"] and results["settings"] == settings:
            print_results(results, nets)  # needs no games: the live run may delete them
            return

    data = ReuseData(comparenets.open_plan(folder, games, settings))
    try:
        positions = data.generated_positions()
        print(f"[Data] {len(data.files)} files, {positions:,} positions")
        if results is None:
            model = load_start_net()
            batch = pick_batch(model)
            shutil.copyfile(
                data_path(START_NET), os.path.join(nets, net_name(START, 0))
            )
            results = {
                "settings": settings,
                "finished": False,
                "batch": batch,
                "start": evaluate(model, data),
                "seeds": {},
            }
            write_json(results_path, results)
        batch = results["batch"]
        print(f"[Training] batch {batch}")
        if batch != BATCH_SIZE:
            print(f"[Warning] run 2 trains with {BATCH_SIZE}, which does not fit here.")

        runs = {
            "uses": (batch, {blocks_for(u, positions): use_label(u) for u in USES}),
            "small batch": (
                batch // SMALL_BATCH_DIVISOR,
                {blocks_for(USES[0], positions): small_batch_label()},
            ),
        }
        for seed in SEEDS:
            finished = results["seeds"].setdefault(str(seed), {})
            for name, (run_batch, labels) in runs.items():
                if all(label in finished for label in labels.values()):
                    continue
                finished.update(train_run(name, seed, run_batch, labels, data, folder))
                write_json(results_path, results)
        results["finished"] = True
        write_json(results_path, results)
        state_path = os.path.join(folder, "state.pt")
        if os.path.exists(state_path):
            os.remove(state_path)
        print_results(results, nets)
    finally:
        data.close()


if __name__ == "__main__":
    main()
