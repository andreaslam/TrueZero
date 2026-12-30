import hashlib
import io
import math
import json
import os
import queue
import re
import shutil
import socket
import threading
import time
import warnings
from contextlib import contextmanager, nullcontext

import network as network
import torch

# the Rust self-play engine loads TorchScript (.pt) via libtorch, so torch.export is not
# a drop-in replacement; silence the jit.save/jit.load deprecation notice
warnings.filterwarnings(
    "ignore", message=r"`torch\.jit\.(load|save)` is deprecated", category=FutureWarning
)
from lib.data.file import DataFile
from lib.data.group import DataGroup
from lib.data.sampler import PositionSampler
from lib.games import Game
from lib.logger import Logger
from lib.loop import LoopBuffer
from lib.train import ScalarTarget, TrainSettings
from paths import data_dir, data_path
from torch import optim


class Server:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.file = None

    def connect(self):
        while not self.try_connect():
            time.sleep(1)

    def try_connect(self) -> bool:
        # a socket whose connect failed cannot be reused, so start from a fresh one
        self.close()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.file = None
        try:
            self.socket.connect((self.host, self.port))
        except OSError as e:
            print(f"Connection failed: {e}. Retrying...")
            return False
        print("Connected to server!")
        self.file = self.socket.makefile("r")
        return True

    def send(self, message):
        message = {"purpose": message}
        obj = json.dumps(message) + "\n"

        try:
            self.socket.sendall(obj.encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            print(f"[Server] Failed to send message: {e}")

    def receive(self):
        assert self.file is not None
        return self.file.readline()

    def close(self):
        try:
            if self.file is not None:
                self.file.close()
        except OSError:
            pass

        try:
            self.socket.close()
        except OSError:
            pass


def serialise_net(model):
    buffer = io.BytesIO()

    with torch.no_grad():
        model.eval()
        torch.jit.save(model, buffer)

    return buffer.getvalue()


# The largest difference in any decoded output (value, WDL, policy probabilities) that folding may
# cause; the same limit as for half precision in executor.rs.
FOLD_TOLERANCE = 0.02


def sample_positions(n, device):
    """Network inputs that look like chess positions: scalar planes and sparse piece planes."""
    generator = torch.Generator().manual_seed(0)
    x = torch.zeros(n, 21, 8, 8)
    x[:, 0] = 1
    x[:, 2:6] = torch.randint(0, 2, (n, 4, 1, 1), generator=generator).float()
    x[:, 7] = torch.randint(0, 50, (n, 1, 1), generator=generator).float()
    piece = (torch.rand(n, 8, 8, generator=generator) / 0.035).long()
    for plane in range(12):
        x[:, 8 + plane] = (piece == plane).float()
    return x.to(device)


def decoded_outputs(model, x, half):
    """The outputs as the search reads them, in half precision (CUDA and MPS only) if asked."""
    if half and x.device.type == "mps":
        x = x.half()  # selects the half-precision copy, see WITH_HALF_PRECISION
        half = False
    with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=half):
        value, policy = model(x)
    value, policy = value.float(), policy.float()
    return torch.cat(
        [value[:, :1].tanh(), value[:, 1:4].softmax(1), value[:, 4:] / 100, policy.softmax(1)], 1
    )


# A net and its half-precision copy; the type of the input selects one. MPS needs this because the
# data generators can only turn on autocast for CUDA, and cannot convert a folded net, whose weights
# are constants. They only use half precision on MPS if the net has the method `has_half`.
WITH_HALF_PRECISION = """
def forward(self, x):
    if x.dtype == torch.float16:
        return self.half_net(x)
    return self.full_net(x)

def has_half(self) -> bool:
    return True
"""


def with_half_precision(plain):
    """The net `plain` (bytes) and its half-precision copy as one net, with BatchNorm folded."""
    # on the CPU: freezing reads many weights, and on MPS each read waits for self-play's batches
    full, half = (torch.jit.load(io.BytesIO(plain), map_location="cpu").eval() for _ in range(2))
    # torch.jit.script would number the class name differently each time, and the server recognises a
    # net that is sent again by its bytes. A compilation unit of its own keeps the name fixed.
    both = torch._C.ScriptModule("WithHalfPrecision", torch._C.CompilationUnit(), False)
    both._register_attribute("training", torch._C.BoolType.get(), False)
    for name, net in (("full_net", full._c), ("half_net", half.half()._c)):
        both._register_attribute(name, net._type(), net)
    both = torch.jit._recursive.wrap_cpp_module(both)
    both.define(WITH_HALF_PRECISION)
    return torch.jit.freeze(both, preserved_attrs=["has_half"])


def add_half_precision(folded, plain, x, expected):
    """The net `plain` (bytes) with BatchNorm folded and a half-precision copy, or `folded` as it is
    if that does not give the `expected` outputs for `x`."""
    try:
        buffer = io.BytesIO()
        torch.jit.save(with_half_precision(plain), buffer)
        both = torch.jit.load(io.BytesIO(buffer.getvalue()), map_location=x.device)
        for half in (False, True):
            with torch.jit.optimized_execution(False):  # optimizing takes longer than this one run
                difference = (decoded_outputs(both, x, half) - expected).abs().max().item()
            if not difference <= FOLD_TOLERANCE:  # also when it is NaN
                raise RuntimeError(f"its outputs differ by {difference:.2g}")
    except Exception as e:
        print(f"[Warning] sending the net without half precision: {e!r}")
        return folded
    print(f"[Training] half precision added for self-play (largest output difference {difference:.1e})")
    return buffer.getvalue()


def serialise_net_for_play(model):
    """The net as bytes for the data generators, with BatchNorm folded into the convolutions.

    The GPU then skips about half of the BatchNorm steps. This works on a copy: `model` keeps its
    BatchNorm. The bytes are loaded again and compared with `model`; if anything is wrong, the net is
    sent as it is. On MPS a half-precision copy is added.
    """
    plain = serialise_net(model)
    try:
        device = next(model.parameters()).device
        copy = torch.jit.load(io.BytesIO(plain), map_location=device).eval()
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.freeze(copy), buffer)
        folded = torch.jit.load(io.BytesIO(buffer.getvalue()), map_location=device)

        x = sample_positions(256, device)
        expected = decoded_outputs(model, x, half=False)
        for half in (False, True) if device.type == "cuda" else (False,):
            difference = (decoded_outputs(folded, x, half) - expected).abs().max().item()
            if not difference <= FOLD_TOLERANCE:  # also when it is NaN
                raise RuntimeError(f"its outputs differ by {difference:.2g}")
    except Exception as e:
        print(f"[Warning] sending the net without folding BatchNorm: {e!r}")
        return plain
    print(f"[Training] BatchNorm folded for self-play (largest output difference {difference:.1e})")
    if device.type == "mps":
        return add_half_precision(buffer.getvalue(), plain, x, expected)
    return buffer.getvalue()


def model_weights_checksum(model):
    checksum = hashlib.sha256()

    with torch.no_grad():
        for name, tensor in sorted(model.state_dict().items()):
            tensor = tensor.detach().cpu().contiguous()

            checksum.update(name.encode("utf-8"))
            checksum.update(str(tensor.dtype).encode("utf-8"))
            checksum.update(str(tuple(tensor.shape)).encode("utf-8"))
            checksum.update(tensor.numpy().tobytes())

    return checksum.hexdigest()


def load_file(games_path):
    return DataFile.open(Game.find("chess"), games_path)


HOST = "127.0.0.1"
PORT = 38475

BUFFER_SIZE = 1500000
BATCH_SIZE = 2048

# Do not train until the replay buffer has at least this many positions.
MIN_BUFFER_TO_TRAIN = 250_000

# Normal training target, in passes over the newly generated positions.
# 0.15 with RECENT_BATCH_FRACTION = 0.5 samples each position ~0.3 times,
# like KZero's samples_per_position = 0.3 (1.0 gave ~2 and overfitted the
# value head).
EPOCHS_PER_GEN = 0.15

# Fraction of normal training batches sampled from the newest generation.
RECENT_BATCH_FRACTION = 0.5

# Small files still need to produce a candidate. Keep this below
# EPOCHS_PER_GEN's step count for a normal ~25k-position file (~3.7 steps),
# or it overrides EPOCHS_PER_GEN.
MIN_TRAINING_STEPS = 4

# IMPORTANT:
# Startup training is NOT treated as one epoch over the entire replay
# buffer. That would massively oversample the newest 2k-5k positions
# through the recent sampler.
#
# Instead, perform a small bootstrap session over the full replay buffer.
STARTUP_TRAINING_STEPS = 16

# ---------------------------------------------------------------
# Training tricks. Run 1 had a constant LR of 1e-3, weight decay 1e-4 and no EMA.
# ---------------------------------------------------------------

# LR = LR_PEAK, ramped linearly from LR_PEAK / LR_WARMUP_STEPS over the first
# LR_WARMUP_STEPS optimiser steps, then multiplied by LR_DROP_FACTOR at each
# step count in LR_DROP_STEPS. Steps are counted by AdamW itself, so the count
# survives restarts with the trainer state, and a fresh optimiser (fresh
# moments) warms up again. AlphaZero, Lc0 and KataGo all use this shape.
LR_PEAK = 1e-3
#
# A step here is BATCH_SIZE samples and each position is sampled ~0.3 times, so
# the drops come at about 80M and 160M positions.
LR_WARMUP_STEPS = 100
LR_DROP_STEPS = (12_000, 24_000)
LR_DROP_FACTOR = 0.3

# AdamW's decoupled decay shrinks every weight by lr * WEIGHT_DECAY per step.
# Run 1 used 1e-4, which did not hold the parameter norm in check (it passed 800).
# Applied before every step, so a new value also takes effect on resume.
WEIGHT_DECAY = 1e-2

# Per-step decay of an exponential moving average of the training weights
# (BatchNorm statistics included). When set, the averaged weights are what get
# evaluated, saved as the candidate and sent for gating and self-play;
# training itself continues on the raw weights. None disables it.
# Counted in steps of BATCH_SIZE samples, ~15 per round, so 0.95 averages over
# the last one or two rounds.
EMA_DECAY = 0.95

# Automatic training batch size. BATCH_SIZE stays the reference batch: the one
# LR_PEAK, LR_*_STEPS, MIN_TRAINING_STEPS, STARTUP_TRAINING_STEPS and
# EMA_DECAY are stated for, and the batch every test metric uses. At start-up
# the trainer finds the largest power-of-two batch, up to AUTO_BATCH_MAX, whose
# forward and backward pass peaks under AUTO_BATCH_MEMORY_FRACTION of the GPU's
# total memory (self-play and gating share the GPU). Each round then uses the
# largest such batch that its sample budget fills at least
# MIN_BATCHES_PER_ROUND times, so samples per position do not change; the LR
# scales by sqrt(batch / BATCH_SIZE) (square-root rule for Adam).
AUTO_BATCH_SIZE = True
AUTO_BATCH_MAX = 16384
AUTO_BATCH_MEMORY_FRACTION = 0.3
MIN_BATCHES_PER_ROUND = 4

# Train a round only once this many new positions have arrived since the last
# round, so small self-play files (cheap to lose on a disconnect) can still
# make large, infrequent rounds. A round's sample budget and its recent-data
# batches cover every file since the last round. 0 trains on every file.
MIN_POSITIONS_PER_ROUND = 100_000

assert BATCH_SIZE > 0 and (BATCH_SIZE & (BATCH_SIZE - 1)) == 0

data_dir("hidden")

DATAFILE_PATH = data_path("hidden/datafile.txt")
TRAINING_LOG_PATH = data_path("hidden/traininglog.txt")
LOG_NPZ_PATH = data_path("log.npz")

# Architecture of tz_0, created when nets/ holds no tz_N.pt (a new run).
NEW_NET_RES_BLOCKS = 16
NEW_NET_HIDDEN = 128
# A new RUN_NAME starts a new run: the first start moves the previous run's nets/, hidden/ and
# log.npz to runs/before_<RUN_NAME>/. Later starts continue the run.
RUN_NAME = "run2"
RUN_MARKER_PATH = data_path("hidden/run_name.txt")

# Accepted nets kept in nets/: the newest KEEP_LAST_NETS and every KEEP_EVERY_NETS-th.
KEEP_LAST_NETS = 10
KEEP_EVERY_NETS = 10

# Below this much free disk, replay files that have left the training window are deleted,
# oldest first. A full disk would silently stop training, because no new file can be stored.
MIN_FREE_DISK_GB = 20

TRAINER_STATE_PATH = data_path("hidden/trainer_state.pt")
TRAINER_STATE_VERSION = 1

LAST_SENT_NET_CHECKSUM = None


def start_run():
    """Move the previous run aside on the first start of RUN_NAME.

    hidden/ holds the marker and the list of replay files, so it moves last: if a
    move fails, the next start carries on with what is left. Game files stay in
    python_client_games/, where the old datafile.txt points; the new run starts
    an empty list, so it does not train on them.
    """
    if os.path.exists(RUN_MARKER_PATH):
        with open(RUN_MARKER_PATH, "r") as f:
            if f.read().strip() == RUN_NAME:
                return

    archive = data_path(f"runs/before_{RUN_NAME}")
    for name in ("nets", "log.npz", "hidden"):
        src, dst = data_path(name), os.path.join(archive, name)
        if not os.path.exists(src) or (os.path.isdir(src) and not os.listdir(src)):
            continue
        if os.path.exists(dst):
            raise SystemExit(
                f"[Run] {RUN_NAME} is new, but {dst} already exists. Move it away "
                "and start again; nothing has been overwritten."
            )
        os.makedirs(archive, exist_ok=True)
        try:
            os.replace(src, dst)
        except OSError as e:
            raise SystemExit(
                f"[Run] could not move {src} to {dst}: {e!r}. Close every other "
                "TrueZero program (and any window open in that folder), then start "
                "again."
            )
        print(f"[Run] moved {src} to {dst}")

    os.makedirs(os.path.dirname(RUN_MARKER_PATH), exist_ok=True)
    with open(RUN_MARKER_PATH, "w") as f:
        f.write(RUN_NAME + "\n")
    print(f"[Run] starting new run {RUN_NAME}")


def thin_accepted_nets(promoted, gen, path):
    """Record accepted net `gen` and delete the one that is no longer worth keeping.

    `promoted` lists the nets accepted since this start, so a net that was already
    there is never deleted.
    """
    promoted.append((gen, path))
    if len(promoted) <= KEEP_LAST_NETS:
        return
    old_gen, old_path = promoted.pop(0)
    if old_gen % KEEP_EVERY_NETS != 0:
        try:
            delete_file_if_exists(old_path)
        except OSError as e:
            print(f"[Warning] could not delete {old_path}: {e!r}")


def free_replay_space(loopbuf):
    """Delete this run's oldest replay files while the disk is nearly full.

    Only files listed in datafile.txt that have left the training window.
    """

    def space_is_low():
        return shutil.disk_usage(data_path(".")).free < MIN_FREE_DISK_GB * 10**9

    if not space_is_low():
        return

    window = {os.path.splitext(str(f.info.bin_path))[0] for f in loopbuf.files}
    with open(DATAFILE_PATH, "r") as f:
        listed = [line.strip() for line in f if line.strip()]

    for base in listed:
        if base in window or not os.path.exists(base + ".bin"):
            continue
        try:
            for ext in (".json", ".off", ".bin"):
                delete_file_if_exists(base + ext)
        except OSError as e:
            print(f"[Warning] could not delete {base}: {e!r}")
            continue
        print(f"[Disk] deleted {base}: outside the training window, disk nearly full")
        if not space_is_low():
            return

    print(f"[Warning] less than {MIN_FREE_DISK_GB} GB free and nothing left to delete.")


def create_optimizer(model):
    return optim.AdamW(
        params=model.parameters(),
        lr=LR_PEAK,
        weight_decay=WEIGHT_DECAY,
    )


def lr_at_step(step):
    """The learning rate for optimiser step `step` (0-based)."""
    lr = LR_PEAK * LR_DROP_FACTOR ** sum(step >= d for d in LR_DROP_STEPS)
    if step < LR_WARMUP_STEPS:
        lr *= (step + 1) / LR_WARMUP_STEPS
    return lr


def optimizer_step_count(op):
    """Optimiser steps taken so far, as recorded in AdamW's own state."""
    return max((int(s["step"]) for s in op.state.values() if "step" in s), default=0)


def samples_trained(op):
    """Training samples so far; older checkpoints count reference batches."""
    group = op.param_groups[0]
    if "samples_trained" in group:
        return group["samples_trained"]
    return optimizer_step_count(op) * BATCH_SIZE


def largest_fitting_batch(fits):
    """Largest power of two in [BATCH_SIZE, AUTO_BATCH_MAX] with fits(batch)."""
    best = BATCH_SIZE
    batch = BATCH_SIZE * 2
    while batch <= AUTO_BATCH_MAX and fits(batch):
        best = batch
        batch *= 2
    return best


def probe_batch(model, batch_size, device):
    """Peak bytes of one forward and backward pass; leaves the model as it was.

    The pass runs in train mode on random inputs, so BatchNorm statistics
    move; they and the weights are restored and the gradients cleared.
    """
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cuda = str(device).startswith("cuda")
    try:
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        x = torch.rand(batch_size, *Game.find("chess").full_input_shape, device=device)
        scalars, policy = model(x)
        (scalars.square().mean() + policy.square().mean()).backward()
        return torch.cuda.max_memory_allocated(device) if cuda else 0
    finally:
        model.load_state_dict(saved)
        for p in model.parameters():
            p.grad = None
        if cuda:
            torch.cuda.empty_cache()


def memory_batch_cap(model, device):
    """The largest training batch this device's memory allows."""
    if not AUTO_BATCH_SIZE or not str(device).startswith("cuda"):
        return BATCH_SIZE

    budget = AUTO_BATCH_MEMORY_FRACTION * torch.cuda.get_device_properties(
        device
    ).total_memory

    def fits(batch):
        try:
            return probe_batch(model, batch, device) <= budget
        except torch.cuda.OutOfMemoryError:
            return False

    cap = largest_fitting_batch(fits)
    print(f"[Training] GPU memory allows training batches up to {cap}.")
    return cap


def round_target_samples(new_positions):
    """Training samples for a round on `new_positions` new positions."""
    target = new_positions * EPOCHS_PER_GEN / max(RECENT_BATCH_FRACTION, 1e-6)
    return max(target, MIN_TRAINING_STEPS * BATCH_SIZE)


def plan_round(target_samples, cap):
    """(batch size, optimiser steps) for a round of `target_samples` samples.

    The largest power-of-two batch up to `cap` that the budget fills at least
    MIN_BATCHES_PER_ROUND times (so recent and full-buffer batches still
    alternate), never below BATCH_SIZE.
    """
    batch = BATCH_SIZE
    while batch * 2 <= cap and target_samples / (batch * 2) >= MIN_BATCHES_PER_ROUND:
        batch *= 2
    return batch, int(target_samples / batch)


class RoundAccumulator:
    """New positions and files received since the last training round."""

    def __init__(self, min_positions):
        self.min_positions = min_positions
        self.positions = 0
        self.files = 0

    def add(self, positions):
        self.positions += positions
        self.files += 1

    def due(self):
        return self.files > 0 and self.positions >= self.min_positions

    def take(self):
        """(positions, files) since the last round; starts a new round."""
        taken = (self.positions, self.files)
        self.positions = 0
        self.files = 0
        return taken


def apply_hyperparameters(op, batch_size=BATCH_SIZE):
    """Set the LR and weight decay of every parameter group for the next step,
    a step of `batch_size` samples, and count those samples.

    The schedule is read in reference batches of BATCH_SIZE samples and the LR
    scaled by sqrt(batch_size / BATCH_SIZE). Called before every step, so the
    constants win over the values op.load_state_dict restores from a
    checkpoint; the sample count is saved with the optimiser.
    """
    done = samples_trained(op)
    lr = lr_at_step(done // BATCH_SIZE) * math.sqrt(batch_size / BATCH_SIZE)
    for group in op.param_groups:
        group["lr"] = lr
        group["weight_decay"] = WEIGHT_DECAY
        group["samples_trained"] = done + batch_size


class WeightEMA:
    """Exponential moving average of a model's state_dict.

    Floating-point entries (weights and BatchNorm running statistics) are
    averaged; integer ones (num_batches_tracked) are copied.
    """

    def __init__(self, model, decay):
        assert 0.0 <= decay < 1.0
        self.decay = decay
        self.reset(model)

    def reset(self, model):
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model, ref_steps=1.0):
        """One step's update; a step of `ref_steps` reference batches decays
        as much as that many reference steps would."""
        weight = 1.0 - self.decay**ref_steps
        for k, v in model.state_dict().items():
            avg = self.state[k]
            if avg.is_floating_point():
                avg.lerp_(v, weight)
            else:
                avg.copy_(v)

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        if set(state) != set(self.state) or any(
            state[k].shape != self.state[k].shape for k in self.state
        ):
            raise ValueError("saved average does not match the network architecture")
        self.state = {k: v.detach().clone() for k, v in state.items()}

    @contextmanager
    def applied(self, model):
        """Swap the averaged weights into `model`, restoring the raw ones after."""
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.state)
        try:
            yield
        finally:
            model.load_state_dict(raw)


def make_ema(model):
    """A WeightEMA of `model` if EMA_DECAY is set, else None."""
    return None if EMA_DECAY is None else WeightEMA(model, EMA_DECAY)


def ema_applied(ema, model):
    return nullcontext() if ema is None else ema.applied(model)


def save_trainer_state(model, op, accepted_gen, candidate_gen, path=None, ema=None):
    """Checkpoint the training weights and optimiser after a training round.

    The accepted net on disk is not enough to resume training: a rejected
    candidate does not reset the training weights, and AdamW's moment
    estimates and step counts exist only in the optimiser. Restarting from the
    accepted net with a fresh optimiser rolls training back to the last
    accepted net, and the first steps afterwards move every parameter by about
    lr whatever its gradient scale (bias-corrected moments from one gradient).

    The checkpoint is serialised in memory, written to a temporary file and
    renamed over the old one, so a crash or a dropped share mid-write leaves the
    previous checkpoint intact. An I/O error only skips this checkpoint.
    """
    path = path or TRAINER_STATE_PATH
    tmp_path = path + ".tmp"

    buffer = io.BytesIO()
    torch.save(
        {
            "version": TRAINER_STATE_VERSION,
            "accepted_gen": accepted_gen,
            "candidate_gen": candidate_gen,
            "model": model.state_dict(),
            "optimizer": op.state_dict(),
            **({"ema": ema.state_dict()} if ema is not None else {}),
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
        print(f"[Warning] failed to save trainer state: {e!r}")
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return False

    return True


def load_trainer_state(model, accepted_gen, device, path=None, ema=None):
    """Restore the training weights and optimiser saved by save_trainer_state.

    Returns the optimiser to train with. The checkpoint is used only if it
    continues from the accepted net: it was written while `accepted_gen` was
    accepted, or by the round whose candidate became `accepted_gen` (whose
    weights are exactly that net). Otherwise, or if the file is unreadable or
    does not fit the model, `model` keeps the accepted net's weights and a fresh
    optimiser is returned.
    """
    path = path or TRAINER_STATE_PATH

    if not os.path.exists(path):
        print("[Training] No trainer state found; starting a fresh optimiser.")
        return create_optimizer(model)

    try:
        state = torch.load(path, map_location=device, weights_only=True)

        if state.get("version") != TRAINER_STATE_VERSION:
            raise ValueError(f"unsupported version {state.get('version')!r}")

        if not state["accepted_gen"] <= accepted_gen <= state["candidate_gen"]:
            raise ValueError(
                f"saved for generations {state['accepted_gen']}..."
                f"{state['candidate_gen']}, but the accepted net is {accepted_gen}"
            )

        current = model.state_dict()
        saved = state["model"]
        if set(saved) != set(current) or any(
            saved[k].shape != current[k].shape for k in current
        ):
            raise ValueError("saved weights do not match the network architecture")

        op = create_optimizer(model)
        op.load_state_dict(state["optimizer"])
        model.load_state_dict(saved)

        if ema is not None:
            try:
                ema.load_state_dict(state["ema"])
            except (KeyError, ValueError):
                print("[Training] No usable weight average saved; starting it here.")
                ema.reset(model)

    except Exception as e:
        print(f"[Warning] ignoring trainer state {path}: {e!r}")
        return create_optimizer(model)

    print(
        "[Training] Resumed training weights and optimiser from "
        f"{path} (saved after training candidate {state['candidate_gen']})."
    )
    return op


def receiver_loop(server, message_queue, receiver_stop_event):
    """
    Continuously receive messages from the server.

    Network reception is deliberately separated from training so that
    server.receive() cannot block the training scheduler.
    """
    while not receiver_stop_event.is_set():
        try:
            received_data = server.receive()

            # Empty string means the peer closed the connection.
            if received_data == "":
                print("[Receiver] Server connection closed.")
                receiver_stop_event.set()
                return

            message_queue.put(received_data)

        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            OSError,
        ) as e:
            print(f"[Receiver] Connection lost: {e}")
            receiver_stop_event.set()
            return

        except Exception as e:
            print(f"[Receiver] Unexpected receive error: {e}")
            receiver_stop_event.set()
            return


def get_message(message_queue, timeout=0.05):
    try:
        return message_queue.get(timeout=timeout)
    except queue.Empty:
        return None


def main():
    game = Game.find("chess")

    # Select exactly one device.
    if torch.cuda.is_available():
        device = "cuda"
    elif (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        device = "mps"
    else:
        device = "cpu"

    print(f"Using: {device}")
    if device == "cpu":
        print(
            f"WARNING: torch {torch.__version__} sees no GPU, so training runs on the CPU "
            "and will be very slow. A version ending in +cpu cannot use a GPU at all."
        )

    start_run()

    data_dir("nets")
    data_dir("hidden")
    data_dir("games")

    training_nets = check_net_exists(
        device,
        r"tz_(\d+)\.pt",
    )

    model_path = get_model_path(training_nets)

    model = torch.jit.load(
        model_path,
        map_location=device,
    ).eval()

    starting_gen = int(
        re.findall(
            r"tz_(\d+)\.pt",
            model_path,
        )[0]
    )

    accepted_model_path = model_path
    accepted_gen = starting_gen

    pending_candidate_path = None
    pending_candidate_gen = None
    promoted_nets = []

    print(f"starting generation: {starting_gen}")

    server = Server(HOST, PORT)
    server.connect()

    # Verification happens synchronously before the receiver thread starts.
    get_verification(
        server,
        "PythonTraining",
    )

    data_paths = get_previous_data_paths()

    loopbuf = LoopBuffer(
        game,
        target_positions=BUFFER_SIZE,
        test_fraction=0.1,
    )

    train_settings = TrainSettings(
        game=game,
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

    # Resume the training weights (which may be ahead of the accepted net) and
    # the optimiser. Self-play still gets `accepted_model_path`.
    ema = make_ema(model)
    op = load_trainer_state(model, accepted_gen, device, ema=ema)
    batch_cap = memory_batch_cap(model, device)

    log = load_previous_data(
        data_paths,
        loopbuf,
    )

    # ---------------------------------------------------------------
    # Startup bootstrap
    #
    # If the replay buffer is already warm, we train a SMALL number
    # of batches from the FULL replay buffer.
    #
    # We do NOT use the recent-generation sampler here.
    # ---------------------------------------------------------------

    startup_training_due = loopbuf.position_count >= MIN_BUFFER_TO_TRAIN

    if startup_training_due:
        print(
            "[Training] Replay buffer already contains "
            f"{loopbuf.position_count:,} positions."
        )

        print(
            "[Training] Buffer is warm; scheduling "
            f"{STARTUP_TRAINING_STEPS} startup training steps."
        )
    else:
        print(
            "[Training] Replay buffer below minimum "
            f"({loopbuf.position_count:,}/"
            f"{MIN_BUFFER_TO_TRAIN:,}); waiting for data."
        )

    # Normal training is triggered by NEW data.
    training_due = False
    new_data = RoundAccumulator(MIN_POSITIONS_PER_ROUND)

    # Receiver thread.
    message_queue = queue.Queue()

    receiver_stop_event = threading.Event()

    receiver_thread = threading.Thread(
        target=receiver_loop,
        args=(
            server,
            message_queue,
            receiver_stop_event,
        ),
        daemon=True,
        name="server-receiver",
    )

    receiver_thread.start()

    stop_requested = False
    next_reconnect_time = 0.0

    while True:
        # ===========================================================
        # 1. Process incoming messages without blocking the trainer.
        # ===========================================================

        received_data = get_message(
            message_queue,
            timeout=0.05,
        )

        if received_data is not None:
            log.start_batch()

            try:
                raw_data = json.loads(received_data)
            except json.JSONDecodeError as e:
                print(f"[Server] Ignoring malformed JSON message: {e}")
                continue

            received_data_string = str(raw_data)

            # -------------------------------------------------------
            # Network request.
            # -------------------------------------------------------

            if "RequestingNet" in received_data_string:
                # Self-play always uses the last net that passed the gate.
                # The training weights may have moved on since (a rejected
                # candidate does not reset them), so never send `model`.
                answer_net_request(
                    accepted_model_path,
                    pending_candidate_path,
                    device,
                    server,
                )

            # -------------------------------------------------------
            # SPRT result.
            # -------------------------------------------------------

            test_result = extract_test_result(raw_data)

            if test_result is not None:
                if pending_candidate_path is None or pending_candidate_gen is None:
                    print("[Training] Ignoring SPRT result with no pending candidate")

                elif test_result.get(
                    "accept_new_net",
                    False,
                ):
                    accepted_gen = pending_candidate_gen

                    accepted_model_path = promote_candidate_net(
                        pending_candidate_path,
                        accepted_gen,
                    )

                    print(f"[Training] Candidate accepted: {accepted_model_path}")
                    thin_accepted_nets(
                        promoted_nets, accepted_gen, accepted_model_path
                    )

                    pending_candidate_path = None
                    pending_candidate_gen = None

                else:
                    # AlphaGo Zero-style gating: the gate decides which net
                    # generates self-play data, not what the trainer keeps.
                    # Reverting here would discard every step since the last
                    # accepted net, so one generation (~16 steps) would have to
                    # clear the 55% bar on its own for training to progress.
                    print(
                        "[Training] Candidate rejected; self-play keeps "
                        f"{accepted_model_path}, training continues"
                    )

                    try:
                        delete_file_if_exists(pending_candidate_path)
                    except OSError as e:
                        print(
                            f"[Warning] could not delete {pending_candidate_path}: {e!r}"
                        )

                    pending_candidate_path = None
                    pending_candidate_gen = None

            # -------------------------------------------------------
            # New data via path.
            # -------------------------------------------------------

            if "JobSendPath" in received_data_string:
                try:
                    data = extract_incoming_data_given_path(
                        loopbuf,
                        log,
                        raw_data,
                    )
                except OSError as e:
                    print(f"[Warning] skipping incoming replay file: {e!r}")
                    continue

                new_data.add(len(data.positions))

                if loopbuf.position_count < MIN_BUFFER_TO_TRAIN:
                    print(
                        "[Training] New data received, but replay "
                        "buffer is still below training minimum."
                    )
                elif new_data.due():
                    training_due = True

                    print("[Training] New generation received; training marked due.")
                else:
                    print(
                        f"[Training] {new_data.positions:,}/"
                        f"{MIN_POSITIONS_PER_ROUND:,} new positions for the next round."
                    )

            # -------------------------------------------------------
            # New data via bytes.
            # -------------------------------------------------------

            if "JobSendData" in received_data_string:
                try:
                    data = extract_incoming_data_given_bytes(
                        loopbuf,
                        log,
                        raw_data,
                    )
                except OSError as e:
                    print(f"[Warning] skipping incoming replay file: {e!r}")
                    continue

                new_data.add(len(data.positions))

                if loopbuf.position_count < MIN_BUFFER_TO_TRAIN:
                    print(
                        "[Training] New data received, but replay "
                        "buffer is still below training minimum."
                    )
                elif new_data.due():
                    training_due = True

                    print("[Training] New generation received; training marked due.")
                else:
                    print(
                        f"[Training] {new_data.positions:,}/"
                        f"{MIN_POSITIONS_PER_ROUND:,} new positions for the next round."
                    )

            # -------------------------------------------------------
            # Explicit shutdown.
            # -------------------------------------------------------

            if "StopServer" in received_data_string:
                print("[Server] Stop requested.")
                stop_requested = True

        # ===========================================================
        # 2. STARTUP BOOTSTRAP TRAINING
        #
        # This happens independently of the generator sending a file.
        # It uses the FULL replay buffer and only 16 steps.
        # ===========================================================

        if (
            startup_training_due
            and loopbuf.position_count >= MIN_BUFFER_TO_TRAIN
            and pending_candidate_path is None
        ):
            candidate_gen = accepted_gen + 1

            print(
                "[Training] Starting startup bootstrap training "
                f"for generation {candidate_gen}."
            )

            # The bootstrap trains on the whole buffer, files so far included.
            new_data.take()

            candidate_path = train_round_or_skip(
                model=model,
                starting_gen=candidate_gen,
                server=server,
                loopbuf=loopbuf,
                train_settings=train_settings,
                op=op,
                log=log,
                data=None,
                startup=True,
                ema=ema,
                batch_cap=batch_cap,
            )

            startup_training_due = False

            if candidate_path is not None:
                pending_candidate_path = candidate_path
                pending_candidate_gen = candidate_gen

                print(
                    f"[Training] Startup candidate {candidate_gen} is now pending SPRT."
                )

        # ===========================================================
        # 3. NORMAL NEW-GENERATION TRAINING
        #
        # Only actual new data makes this due.
        # ===========================================================

        if (
            training_due
            and loopbuf.position_count >= MIN_BUFFER_TO_TRAIN
            and pending_candidate_path is None
        ):
            candidate_gen = accepted_gen + 1

            print(f"[Training] Starting training for generation {candidate_gen}.")

            new_positions, new_files = new_data.take()

            candidate_path = train_round_or_skip(
                model=model,
                starting_gen=candidate_gen,
                server=server,
                loopbuf=loopbuf,
                train_settings=train_settings,
                op=op,
                log=log,
                startup=False,
                ema=ema,
                batch_cap=batch_cap,
                new_positions=new_positions,
                new_files=new_files,
            )

            training_due = False

            if candidate_path is not None:
                pending_candidate_path = candidate_path
                pending_candidate_gen = candidate_gen

                print(f"[Training] Candidate {candidate_gen} is now pending SPRT.")

        # ===========================================================
        # 4. Shutdown.
        # ===========================================================

        if stop_requested:
            receiver_stop_event.set()
            server.close()

            print("[Server] Connection closed.")
            break

        # A dropped connection must not stop training: reconnect, re-verify and
        # restart the receiver. Messages sent while disconnected are lost; a
        # pending candidate stays pending until the server reports on it.
        if receiver_stop_event.is_set() and time.time() >= next_reconnect_time:
            print("[Server] Connection lost; reconnecting.")
            server.close()
            try:
                connected = server.try_connect()
                if connected:
                    get_verification(server, "PythonTraining")
            except (OSError, ConnectionError, json.JSONDecodeError) as e:
                print(f"[Server] Reconnect failed: {e!r}")
                connected = False

            if connected:
                receiver_stop_event = threading.Event()
                receiver_thread = threading.Thread(
                    target=receiver_loop,
                    args=(
                        server,
                        message_queue,
                        receiver_stop_event,
                    ),
                    daemon=True,
                    name="server-receiver",
                )
                receiver_thread.start()
                print("[Server] Reconnected.")
            else:
                next_reconnect_time = time.time() + RECONNECT_INTERVAL_S


def extract_incoming_data_given_bytes(
    loopbuf,
    log,
    raw_data,
):
    bin_data = raw_data["purpose"]["JobSendData"][0]
    off_data = raw_data["purpose"]["JobSendData"][1]
    meta_data = raw_data["purpose"]["JobSendData"][2]

    bin_data, off_data, meta_data = (
        bytes(dict(bin_data)["BinFile"]),
        bytes(dict(off_data)["OffFile"]),
        bytes(dict(meta_data)["MetaDataFile"]),
    )

    data_dir("python_client_games")

    # nanoseconds: two files arriving within the same second must not overwrite each other
    path = data_path(f"python_client_games/temp_games_{time.time_ns()}")

    try:
        free_replay_space(loopbuf)
    except OSError as e:
        print(f"[Warning] could not free disk space: {e!r}")

    decoded_string = meta_data.decode("utf-8")
    data = json.loads(decoded_string)

    try:
        with open(path + ".bin", "wb") as file:
            file.write(bin_data)

        with open(path + ".off", "wb") as file:
            file.write(off_data)

        with open(path + ".json", "w") as file:
            json.dump(
                data,
                file,
                indent=4,
            )
    except OSError:
        # not in datafile.txt yet, so nothing else would ever delete these
        for ext in (".json", ".off", ".bin"):
            try:
                delete_file_if_exists(path + ext)
            except OSError:
                pass
        raise

    with open(DATAFILE_PATH, "a") as f:
        f.write(path + "\n")

    print(path)

    data = load_file(path)

    loopbuf.append(
        log,
        data,
    )

    print(
        "[loaded files] buffer size:",
        loopbuf.position_count,
    )

    log.finished_data()

    try:
        log.save(LOG_NPZ_PATH)
    except Exception:
        print("[Warning] failed to save log.npz")

    return data


RECONNECT_INTERVAL_S = 5.0


def reopen_buffer_files(loopbuf):
    """Replace every replay-buffer file with freshly opened handles.

    The buffer keeps files open for the whole run. On a network drive the old
    handles can go stale after the share reconnects, and reads then fail
    (Windows reports e.g. "network name deleted" as EINVAL). A file that cannot be
    reopened is dropped from the buffer, with the reason printed.
    """
    kept = []
    for old in loopbuf.files:
        base = os.path.splitext(str(old.info.bin_path))[0]
        try:
            old.close()
        except OSError:
            pass
        try:
            kept.append(load_file(base))
        except (OSError, AssertionError) as e:
            print(f"[Warning] dropping replay file {base} from the buffer: {e!r}")
            loopbuf.position_count -= len(old.positions)
            loopbuf.simulation_count -= old.info.simulation_count
    loopbuf.files = kept


def train_round_or_skip(**kwargs):
    """Run one training round on fresh file handles; skip the round on an I/O error."""
    loopbuf = kwargs["loopbuf"]
    reopen_buffer_files(loopbuf)
    if loopbuf.position_count < MIN_BUFFER_TO_TRAIN:
        print("[Training] Buffer below minimum after dropping unreadable files.")
        return None
    try:
        return full_train_and_send(**kwargs)
    except OSError as e:
        print(f"[Warning] training round skipped after an I/O error: {e!r}")
        return None


def full_train_and_send(
    model,
    starting_gen,
    server,
    loopbuf,
    train_settings,
    op,
    log,
    data=None,
    startup=False,
    ema=None,
    batch_cap=BATCH_SIZE,
    new_positions=None,
    new_files=1,
):
    if loopbuf.position_count < MIN_BUFFER_TO_TRAIN:
        return None

    if startup:
        batch_size, num_steps_training = plan_round(
            STARTUP_TRAINING_STEPS * BATCH_SIZE, batch_cap
        )
        (
            train_sampler,
            test_sampler,
            last_gen_test_sampler,
        ) = initialise_startup_samplers(loopbuf, train_batch_size=batch_size)

        model.train()

        print(
            f"[Training] startup bootstrap: {num_steps_training} full-replay "
            f"steps of {batch_size}"
        )

        train_startup(
            model=model,
            train_settings=train_settings,
            op=op,
            log=log,
            train_sampler=train_sampler,
            num_steps_training=num_steps_training,
            ema=ema,
            batch_size=batch_size,
        )

    else:
        if new_positions is None:
            new_positions = len(data.positions) if data is not None else 0

        batch_size, num_steps_training = plan_round(
            round_target_samples(new_positions),
            batch_cap,
        )
        (
            train_sampler,
            recent_train_sampler,
            test_sampler,
            last_gen_test_sampler,
        ) = initialise_samplers(
            loopbuf, train_batch_size=batch_size, recent_files=new_files
        )

        model.train()

        print("[Training] training model!")
        print(
            "[Training] new positions:",
            new_positions,
            "in",
            new_files,
            "file(s)",
        )
        print(
            "[Training] num_steps_training:",
            num_steps_training,
            "batch size:",
            batch_size,
        )

        train_net(
            model=model,
            train_settings=train_settings,
            op=op,
            log=log,
            train_sampler=train_sampler,
            recent_train_sampler=recent_train_sampler,
            num_steps_training=num_steps_training,
            ema=ema,
            batch_size=batch_size,
        )

    save_trainer_state(
        model,
        op,
        accepted_gen=starting_gen - 1,
        candidate_gen=starting_gen,
        ema=ema,
    )

    # With EMA_DECAY set, the candidate is the weight average; training
    # continues on the raw weights once this block restores them.
    with ema_applied(ema, model):
        return evaluate_save_and_send(
            model,
            starting_gen,
            server,
            train_settings,
            log,
            test_sampler,
            last_gen_test_sampler,
        )


def evaluate_save_and_send(
    model,
    starting_gen,
    server,
    train_settings,
    log,
    test_sampler,
    last_gen_test_sampler,
):
    test_net(
        model,
        train_settings,
        log,
        test_sampler,
        last_gen_test_sampler,
    )

    log.finished_data()

    try:
        log.save(LOG_NPZ_PATH)
    except Exception:
        print("[Warning] failed to save log.npz")

    model_path = save_candidate_net(
        model,
        starting_gen,
    )

    if send_new_net(
        model_path,
        model,
        server,
    ):
        return model_path

    delete_file_if_exists(model_path)

    return None


def train_startup(
    model,
    train_settings,
    op,
    log,
    train_sampler,
    num_steps_training,
    ema=None,
    batch_size=BATCH_SIZE,
):
    """
    Startup bootstrap training.

    IMPORTANT:
    This sampler is the full replay sampler, NOT the recent-generation
    sampler. Therefore the 16 startup batches are distributed across the
    replay buffer rather than hammering the final 2k-5k position file.
    """
    for step in range(num_steps_training):
        if step != 0:
            log.start_batch()

        batch = train_sampler.next_batch()

        apply_hyperparameters(op, batch_size)
        train_settings.train_step(
            batch,
            network=model,
            optimizer=op,
            logger=log,
        )
        if ema is not None:
            ema.update(model, ref_steps=batch_size / BATCH_SIZE)

    train_sampler.close()


def send_new_net(
    model_path,
    model,
    server,
):
    if is_duplicate_net(model):
        print("[Training] Network weights unchanged; skipping duplicate net send")

        return False

    msg = {"NewNetworkPath": model_path}

    server.send(msg)

    return send_net_in_bytes(
        model,
        server,
        force=True,
    )


def save_candidate_net(
    model,
    starting_gen,
):
    model_path = data_path(f"nets/tz_candidate_{starting_gen}.pt")

    print(model_path)

    model.eval()

    # Serialised in memory first, so a drive error is an OSError the caller can
    # retry; torch.jit.save to a path raises RuntimeError instead.
    with torch.no_grad():
        net_data = serialise_net(model)

    with open(model_path, "wb") as f:
        f.write(net_data)

    if not os.path.exists(DATAFILE_PATH):
        with open(DATAFILE_PATH, "w"):
            pass

    return model_path


def retry_io(action, operation, attempts=30):
    """Repeat a file operation while it fails: the data folder may be on a network drive."""
    for attempt in range(attempts):
        try:
            return operation()
        except OSError as e:
            if attempt == attempts - 1:
                raise
            print(f"[Warning] I/O error {action}: {e!r}; trying again")
            time.sleep(1.0)


def promote_candidate_net(
    candidate_path,
    accepted_gen,
):
    accepted_path = data_path(f"nets/tz_{accepted_gen}.pt")

    if os.path.abspath(candidate_path) != os.path.abspath(accepted_path):
        retry_io(
            "promoting a net", lambda: os.replace(candidate_path, accepted_path)
        )

    # check_net_exists rebuilds this list from nets/ on every start
    try:
        with open(
            TRAINING_LOG_PATH,
            "a",
        ) as f:
            f.write(accepted_path + "\n")
    except OSError as e:
        print(f"[Warning] could not update {TRAINING_LOG_PATH}: {e!r}")

    return accepted_path


def delete_file_if_exists(path):
    if path and os.path.exists(path):
        os.remove(path)


def extract_test_result(raw_data):
    purpose = raw_data.get(
        "purpose",
        {},
    )

    if isinstance(purpose, dict) and "TestResult" in purpose:
        return purpose["TestResult"]

    return None


def test_net(
    model,
    train_settings,
    log,
    test_sampler,
    last_gen_test_sampler,
):
    with torch.no_grad():
        model.eval()

        test_batch = test_sampler.next_batch()

        train_settings.evaluate_batch(
            network=model,
            batch=test_batch,
            log_prefix="test",
            logger=log,
        )

        last_gen_test_batch = last_gen_test_sampler.next_batch()

        train_settings.evaluate_batch(
            network=model,
            batch=last_gen_test_batch,
            log_prefix="last gen test",
            logger=log,
        )

    test_sampler.close()
    last_gen_test_sampler.close()


def train_net(
    model,
    train_settings,
    op,
    log,
    train_sampler,
    recent_train_sampler,
    num_steps_training,
    ema=None,
    batch_size=BATCH_SIZE,
):
    recent_interval = max(
        1,
        round(1 / RECENT_BATCH_FRACTION),
    )

    for gen in range(num_steps_training):
        if gen != 0:
            log.start_batch()

        use_recent = RECENT_BATCH_FRACTION > 0 and gen % recent_interval == 0

        sampler = recent_train_sampler if use_recent else train_sampler

        batch = sampler.next_batch()

        apply_hyperparameters(op, batch_size)
        train_settings.train_step(
            batch,
            network=model,
            optimizer=op,
            logger=log,
        )
        if ema is not None:
            ema.update(model, ref_steps=batch_size / BATCH_SIZE)

    train_sampler.close()
    recent_train_sampler.close()


def initialise_samplers(loopbuf, train_batch_size=BATCH_SIZE, recent_files=1):
    train_sampler = loopbuf.sampler(
        batch_size=train_batch_size,
        unroll_steps=None,
        include_final=False,
        random_symmetries=False,
        only_last_gen=False,
        test=False,
    )

    if recent_files <= 1:
        recent_train_sampler = loopbuf.sampler(
            batch_size=train_batch_size,
            unroll_steps=None,
            include_final=False,
            random_symmetries=False,
            only_last_gen=True,
            test=False,
        )
    else:
        # The same sampler LoopBuffer.sampler builds for only_last_gen, over
        # every file since the last round instead of the newest one.
        group = DataGroup.from_files(
            loopbuf.game,
            loopbuf.files[-recent_files:],
            0.0,
            1 - loopbuf.test_fraction,
        )
        recent_train_sampler = PositionSampler(
            group,
            train_batch_size,
            unroll_steps=None,
            include_final=False,
            include_final_for_each=False,
            random_symmetries=False,
            threads=1,
        )

    test_sampler = loopbuf.sampler(
        batch_size=BATCH_SIZE,
        unroll_steps=None,
        include_final=False,
        random_symmetries=False,
        only_last_gen=False,
        test=True,
    )

    last_gen_test_sampler = loopbuf.sampler(
        batch_size=BATCH_SIZE,
        unroll_steps=None,
        include_final=False,
        random_symmetries=False,
        only_last_gen=True,
        test=True,
    )

    return (
        train_sampler,
        recent_train_sampler,
        test_sampler,
        last_gen_test_sampler,
    )


def initialise_startup_samplers(loopbuf, train_batch_size=BATCH_SIZE):
    """
    Startup-specific samplers.

    The training sampler covers the FULL replay buffer.

    There is deliberately no recent training sampler here. Startup
    training is a bootstrap operation, not a full training generation.
    """
    train_sampler = loopbuf.sampler(
        batch_size=train_batch_size,
        unroll_steps=None,
        include_final=False,
        random_symmetries=False,
        only_last_gen=False,
        test=False,
    )

    test_sampler = loopbuf.sampler(
        batch_size=BATCH_SIZE,
        unroll_steps=None,
        include_final=False,
        random_symmetries=False,
        only_last_gen=False,
        test=True,
    )

    last_gen_test_sampler = loopbuf.sampler(
        batch_size=BATCH_SIZE,
        unroll_steps=None,
        include_final=False,
        random_symmetries=False,
        only_last_gen=True,
        test=True,
    )

    return (
        train_sampler,
        test_sampler,
        last_gen_test_sampler,
    )


def extract_incoming_data_given_path(
    loopbuf,
    log,
    raw_data,
):
    file_path = raw_data["purpose"]["JobSendPath"]

    with open(
        DATAFILE_PATH,
        "a",
    ) as f:
        f.write(file_path + "\n")

    data = load_file(file_path)

    loopbuf.append(
        log,
        data,
    )

    print(
        "[loaded files] buffer size:",
        loopbuf.position_count,
    )

    log.finished_data()

    try:
        log.save(LOG_NPZ_PATH)
    except Exception:
        print("[Warning] failed to save log.npz")

    return data


def is_duplicate_net(model):
    return LAST_SENT_NET_CHECKSUM == model_weights_checksum(model)


def send_net_in_bytes(
    model,
    server,
    force=False,
):
    global LAST_SENT_NET_CHECKSUM

    checksum = model_weights_checksum(model)

    if not force and LAST_SENT_NET_CHECKSUM == checksum:
        print("[Training] Network weights unchanged; skipping duplicate net send")

        return False

    net_send = serialise_net_for_play(model)

    msg = {"NewNetworkData": [byte for byte in net_send]}

    server.send(msg)

    LAST_SENT_NET_CHECKSUM = checksum

    return True


def send_model_from_path(
    model_path,
    device,
    server,
):
    print(f"[Training] Sending accepted net: {model_path}")

    accepted_model = torch.jit.load(
        model_path,
        map_location=device,
    ).eval()

    return send_net_in_bytes(
        accepted_model,
        server,
        force=True,
    )


def answer_net_request(accepted_path, pending_path, device, server):
    """Send the accepted net, then the candidate still waiting for a verdict.

    The server asks each time the trainer connects. After a dropped connection the
    candidate or its verdict may have been lost, and training waits for that verdict.
    """
    send_model_from_path(accepted_path, device, server)
    if pending_path is not None:
        print(f"[Training] Sending the pending candidate again: {pending_path}")
        send_model_from_path(pending_path, device, server)


def load_previous_data(
    data_paths,
    loopbuf,
):
    log = Logger()

    if data_paths:
        data_paths = list(dict.fromkeys(data_paths))

        for file in data_paths:
            try:
                data = load_file(file)

                loopbuf.append(
                    None,
                    data,
                )

            except Exception as e:
                print(f"[Warning] skipping replay file {file}: {e}")
                continue

    if os.path.exists(LOG_NPZ_PATH):
        try:
            log = log.load(LOG_NPZ_PATH)

            print("loaded log")

        except Exception as e:
            print("[Error]", e)

            os.remove(LOG_NPZ_PATH)

    print(
        "[loaded files] buffer size:",
        loopbuf.position_count,
    )

    return log


def get_verification(
    server,
    identity,
):
    while True:
        server.send({"Initialise": identity})

        received_data = server.receive()

        if received_data == "":
            raise ConnectionError("Server disconnected during verification.")

        received_data = json.loads(received_data)

        purpose = str(received_data)

        if "IdentityConfirmation" in purpose and identity in purpose:
            break

    print("identity verified")


def get_previous_data_paths():
    data_paths = None

    if os.path.isfile(DATAFILE_PATH):
        with open(
            DATAFILE_PATH,
            "r",
        ) as f:
            data_paths = f.readlines()

        data_paths = [item.strip() for item in data_paths if item != ""]

        data_paths = [
            x
            for x in data_paths
            if os.path.isfile(x.strip() + ".bin")
            and os.path.isfile(x.strip() + ".json")
            and os.path.isfile(x.strip() + ".off")
        ]

    else:
        with open(
            DATAFILE_PATH,
            "w+",
        ):
            pass

    return data_paths


def get_model_path(training_nets):
    if os.path.isfile(TRAINING_LOG_PATH):
        with open(
            TRAINING_LOG_PATH,
            "r",
        ) as f:
            recorded_sessions = f.readlines()

        recorded_sessions = [item.strip() for item in recorded_sessions if item != ""]

        if recorded_sessions != training_nets:
            with open(
                TRAINING_LOG_PATH,
                "w",
            ) as f:
                f.write("\n".join(training_nets) + "\n")

            recorded_sessions = training_nets

    else:
        with open(
            TRAINING_LOG_PATH,
            "w",
        ) as f:
            f.write(training_nets[-1] + "\n")

        recorded_sessions = training_nets

    model_path = recorded_sessions[-1].strip()

    return model_path


def reset_log_npz(attempts=5):
    """Delete log.npz, retrying briefly (network drives can hold the file for a moment)."""
    for attempt in range(attempts):
        try:
            os.remove(LOG_NPZ_PATH)
            print("[Training] New run: reset log.npz")
            return
        except FileNotFoundError:
            return
        except OSError as e:
            if attempt == attempts - 1:
                raise
            print(f"[Warning] could not delete log.npz yet ({e!r}); retrying")
            time.sleep(1.0)


def check_net_exists(
    device,
    pattern,
):
    training_nets = []
    net_id = {}

    for net in os.listdir(data_dir("nets")):
        match = re.match(
            pattern,
            net,
        )

        if match:
            group = int(match.groups()[0])

            net_id[data_path(f"nets/{net}")] = group

            training_nets.append(net)

    net_id = dict(
        sorted(
            net_id.items(),
            key=lambda x: x[1],
        )
    )

    training_nets = list(net_id.keys())

    if not os.listdir(data_dir("nets")) or not training_nets:
        # A brand new run must not inherit metrics from a previous run. Done before tz_0
        # exists, so a failure here leaves the next start still treated as a new run.
        reset_log_npz()

        with torch.no_grad():
            net = torch.jit.script(
                network.TrueNet(
                    num_resBlocks=NEW_NET_RES_BLOCKS,
                    num_hidden=NEW_NET_HIDDEN,
                ).to(device)
            ).eval()

            torch.jit.save(
                net,
                data_path("nets/tz_0.pt"),
            )

        with open(
            TRAINING_LOG_PATH,
            "w+",
        ) as f:
            f.write(data_path("nets/tz_0.pt") + "\n")

        training_nets.append(data_path("nets/tz_0.pt"))

    return training_nets


if __name__ == "__main__":
    main()
