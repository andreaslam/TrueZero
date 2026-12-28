"""Train several networks on the same saved games and compare their held-out loss."""

from typing import Callable, NamedTuple

import candidates  # noqa: F401
import network  # noqa: F401
from lib.data.group import split_index  # noqa: F401
from paths import data_dir, data_path  # noqa: F401
from trainonly import TRAIN_SETTINGS, list_data_files  # noqa: F401

MAX_POSITIONS = 0
TEST_FRACTION = 0.0
TEST_POSITIONS = 0
BATCH_SIZE = 0
EVAL_EVERY = 0
LR_WARMUP_STEPS = 0
SPEED_BATCH = 0
SPEED_REPS = 0
SEEDS = ()
BASELINE = ""


class Candidate(NamedTuple):
    make: Callable
    lr: float


NETS = {}


class GameData:
    def __init__(self, files):
        raise NotImplementedError


def choose_files(folder):
    raise NotImplementedError


def total_steps_for(positions):
    raise NotImplementedError


def net_file(name, seed):
    raise NotImplementedError


def save_state(*args):
    raise NotImplementedError


def passes(new, base):
    raise NotImplementedError


def main():
    raise NotImplementedError
