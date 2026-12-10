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
import os
import re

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
        raise NotImplementedError

    def __call__(self, bi: int) -> float:
        raise NotImplementedError


def make_schedule(kind: str, total_steps: int) -> Schedule:
    """The learning rate at optimiser step `bi` (from 0) of a run of `total_steps`.

    A linear warm-up of LR_WARMUP_STEPS to LR_PEAK, then `kind` over the rest.
    """
    raise NotImplementedError


def total_steps_for(position_count: int) -> int:
    """Optimiser steps for EPOCHS passes over the training split of the buffer."""
    raise NotImplementedError


def create_optimizer(model):
    raise NotImplementedError


def list_data_files(folder: str):
    """Data file paths without extension, oldest first.

    Only files with all of .bin, .json and .off count. client.py names files
    temp_games_<time_ns>, so the number orders them; LoopBuffer evicts the
    first files once BUFFER_SIZE is exceeded, so the order decides which are kept.
    """
    raise NotImplementedError


def params_finite(model) -> bool:
    raise NotImplementedError


def run_steps(model, op, schedule, next_batch, train_step, logger, start, stop):
    """Run optimiser steps start..stop-1, setting the LR from `schedule` before
    each one. Returns `stop`, the number of steps done."""
    raise NotImplementedError


def save_checkpoint(path, model, op, step, total_steps) -> bool:
    """Atomically save weights, optimiser and schedule position.

    Written in memory, then to `path`.tmp (fsync) and renamed over `path`, so a
    crash or a dropped network share mid-write keeps the previous checkpoint.
    Returns False, and keeps the previous checkpoint, on an I/O error.
    """
    raise NotImplementedError


def load_checkpoint(path, model, op, device):
    """Restore a checkpoint saved by save_checkpoint into `model` and `op`.

    Returns (step, total_steps), or None, leaving `model` and `op` untouched, if
    there is no usable checkpoint (missing, unreadable, other version or other
    architecture). WEIGHT_DECAY is applied again after loading, so changing the
    constant takes effect on resume (the LR is set by the schedule every step).
    """
    raise NotImplementedError


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
