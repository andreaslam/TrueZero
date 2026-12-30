"""Train the from-to policy head on run 2's newest net, with everything else frozen.

The run can go on: this reads nets/ and python_client_games/ and writes only to
experiment_nets/head/. It uses the newest games, because those are the ones the current policy
head has learned from. Nothing in the run changes until switchhead.py.

1. Run from src/python on the training PC:

    uv run python trainhead.py

2. Rank the new net against the current one, from src/rust (step 1 prints the folder):

    cargo run --release --bin folderenginetest -- experiment_nets/head/tz_N

3. If it is not weaker, see switchhead.py.

The value outputs stay exactly those of tz_N. Running it again starts from the then newest net.
Every parameter is a constant below; the learning rate, weight decay and weight average are
those of client.py.
"""

import copy
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import client
import comparenets
from candidates import with_from_to_head
from comparenets import GameData, Metrics, evaluate, write_atomically
from lib.util import DEVICE
from paths import data_dir, data_path
from trainonly import TRAIN_SETTINGS, params_finite

OUTPUT_FOLDER = "experiment_nets/head"
HEAD_FILE = "experiment_nets/head/head.pt"

POSITIONS = 3_000_000  # newest games; the live trainer's window is 1.5M
STEPS = 4000  # batches of comparenets.BATCH_SIZE
EVAL_EVERY = 500

# The frozen part must keep its BatchNorm statistics; the head itself has no BatchNorm.
HEAD_SETTINGS = copy.copy(TRAIN_SETTINGS)
HEAD_SETTINGS.train_in_eval_mode = True


def newest_net():
    """(generation, path) of the newest accepted net."""
    folder = data_path("nets")
    names = os.listdir(folder) if os.path.isdir(folder) else []
    gens = [
        int(m.group(1)) for m in (re.fullmatch(r"tz_(\d+)\.pt", n) for n in names) if m
    ]
    if not gens:
        raise SystemExit(f"[Error] no tz_N.pt in {folder}.")
    return max(gens), os.path.join(folder, f"tz_{max(gens)}.pt")


def new_folder(rel):
    """`rel`, or the first of rel_2, rel_3, ... that does not exist."""
    free, number = rel, 2
    while os.path.exists(data_path(free)):
        free, number = f"{rel}_{number}", number + 1
    return free


def open_games(positions):
    folder = data_path(comparenets.GAME_FOLDER)
    files = comparenets.choose_files(folder, positions) if os.path.isdir(folder) else []
    if not files:
        raise SystemExit(f"[Error] no usable data files in {folder}.")
    return GameData(files)


def train_head(net, data):
    """Train net.policyHead only. Returns its optimiser, its average and the losses."""
    net.requires_grad_(False)
    net.policyHead.requires_grad_(True)
    op = client.create_optimizer(net.policyHead)
    average = client.WeightEMA(net.policyHead, client.EMA_DECAY or 0.0)
    no_log = Metrics()
    losses = []
    start = time.perf_counter()

    def report(step):
        with average.applied(net.policyHead):
            losses.append(evaluate({"new": net}, data)["new"])
        left = (STEPS - step) * (time.perf_counter() - start) / max(step, 1) / 60
        print(
            f"[Head] step {step}/{STEPS}, about {left:.0f} min left: held-out policy "
            f"{losses[-1]['policy']:.4f}  top-1 {losses[-1]['top1']:.4f}"
        )

    report(0)
    # one thread reads the next batch while the head trains on the current one
    with ThreadPoolExecutor(max_workers=1) as reader:
        upcoming = reader.submit(data.train_batch, 0, 0)
        for step in range(1, STEPS + 1):
            batch = upcoming.result()
            if step < STEPS:
                upcoming = reader.submit(data.train_batch, 0, step)
            client.apply_hyperparameters(op, len(batch))
            HEAD_SETTINGS.train_step(batch, net, op, no_log)
            average.update(net.policyHead, ref_steps=len(batch) / client.BATCH_SIZE)
            if step % EVAL_EVERY == 0 or step == STEPS:
                report(step)
    if not params_finite(net):
        raise SystemExit("[Error] the head has non-finite weights. Nothing was saved.")
    return op, average, losses


def main():
    if DEVICE != "cuda":
        print("[Warning] no GPU found: this will be very slow.")
    gen, path = newest_net()
    # a new folder each time: folderenginetest keeps the games of a net by its file name
    output = new_folder(f"{OUTPUT_FOLDER}/tz_{gen}")
    folder = data_dir(output)
    old_path = os.path.join(folder, f"tz_{gen}.pt")
    shutil.copyfile(path, old_path)  # the run may delete its own copy meanwhile
    old = torch.jit.load(old_path, map_location=DEVICE).eval()
    torch.manual_seed(0)
    net = with_from_to_head(old.state_dict()).to(DEVICE).eval()

    data = open_games(POSITIONS)
    try:
        current = evaluate({"old": old}, data)["old"]
        print(
            f"[Head] tz_{gen} on {len(data.test_indices):,} held-out positions of "
            f"{len(data.files)} files: policy {current['policy']:.4f}  "
            f"top-1 {current['top1']:.4f}"
        )
        op, average, losses = train_head(net, data)
    finally:
        data.close()

    names = [name for name, _ in net.policyHead.named_parameters()]
    moments = op.state_dict()["state"]
    head = {
        "trained_on": gen,
        "weights": net.policyHead.state_dict(),
        "average": average.state_dict(),
        "moments": {name: moments[i] for i, name in enumerate(names)},
    }
    write_atomically(data_path(HEAD_FILE), lambda tmp: torch.save(head, tmp))
    with average.applied(net.policyHead):
        played = torch.jit.script(net.eval())
        write_atomically(
            os.path.join(folder, "from_to.pt"), lambda tmp: torch.jit.save(played, tmp)
        )
    print(
        f"[Head] held-out policy loss: current head {current['policy']:.4f}, from-to head "
        f"{losses[-1]['policy']:.4f}\nNext, from src/rust: cargo run --release --bin "
        f"folderenginetest -- {output}"
    )
    return losses


if __name__ == "__main__":
    main()
