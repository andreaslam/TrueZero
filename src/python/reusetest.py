"""Stub."""

from lib.util import DEVICE  # noqa: F401
from paths import data_dir, data_path  # noqa: F401
from trainonly import TRAIN_SETTINGS  # noqa: F401

START_NET = "experiment_nets/reuse_start.pt"
USES = ()
SEEDS = ()
BATCH_SIZE = EVAL_EVERY = TRAIN_CHECK_POSITIONS = 0


def missing(*args):
    raise NotImplementedError


main = save_state = blocks_for = net_name = pick_batch = missing
gpu_memory = verdict = elo_gains = missing
