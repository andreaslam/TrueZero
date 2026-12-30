"""Let run 2 continue with the from-to policy head that trainhead.py trained.

STOP client.py FIRST. The server and main can stay open. Run from src/python:

    uv run python switchhead.py          then start client.py again
    uv run python switchhead.py back     undoes the switch, also days later

The switch writes nets/tz_N+1.pt and hidden/trainer_state.pt: the same trunk, value head, AdamW
moments, weight average and learning rate schedule as before, with the new policy head. Before
that it checks on the newest held-out games that the new head is not worse than the current one,
and copies the old net and state to runs/before_from_to_head/.

`back` restores that copy. The training since the switch is moved to runs/, not deleted; the
games stay in the replay buffer.
"""

import os
import re
import shutil
import sys

import torch

import client
from candidates import with_from_to_head
from comparenets import evaluate, write_atomically
from lib.util import DEVICE
from paths import data_dir, data_path
from trainhead import HEAD_FILE, new_folder, newest_net, open_games

BACKUP = "runs/before_from_to_head"
UNDONE = "runs/from_to_head_undone"
CHECK_POSITIONS = 500_000  # newest games, a tenth of them held out
MAX_LOSS_INCREASE = 0.0  # of the held-out policy loss, against the current head


def load_run():
    """The newest net's generation and path, and the trainer state that continues it."""
    gen, path = newest_net()
    if not os.path.exists(client.TRAINER_STATE_PATH):
        raise SystemExit(f"[Error] no trainer state at {client.TRAINER_STATE_PATH}.")
    state = torch.load(client.TRAINER_STATE_PATH, map_location="cpu", weights_only=True)
    # the rule of client.load_trainer_state
    if not state["accepted_gen"] <= gen <= state["candidate_gen"]:
        raise SystemExit(
            f"[Error] the trainer state is for nets {state['accepted_gen']} to "
            f"{state['candidate_gen']}, but the newest net is tz_{gen}. Start client.py, let it "
            "finish one training round, stop it and try again."
        )
    return gen, path, state


def join(trunk, head):
    """`trunk`, a state_dict of the old net, as a TorchScript net with the new policy head."""
    net = with_from_to_head(trunk)
    net.policyHead.load_state_dict(head)
    return torch.jit.script(net).eval()


def join_optimiser(net, old_net, saved, moments):
    """AdamW for `net`: the saved moments, matched by name, and those of the new head."""
    old_index = {name: i for i, (name, _) in enumerate(old_net.named_parameters())}
    state = {}
    for i, (name, _) in enumerate(net.named_parameters()):
        if name.startswith("policyHead."):
            state[i] = moments[name.removeprefix("policyHead.")]
        else:
            state[i] = saved["state"][old_index[name]]
    group = {**saved["param_groups"][0], "params": list(range(len(state)))}
    op = client.create_optimizer(net)
    op.load_state_dict({"state": state, "param_groups": [group]})
    return op


def check_head(old_net, new_net):
    """Stop unless the new head is as good as the current one on the newest held-out games."""
    data = open_games(CHECK_POSITIONS)
    try:
        result = evaluate({"old": old_net.to(DEVICE), "new": new_net.to(DEVICE)}, data)
    finally:
        data.close()
        old_net.cpu()
        new_net.cpu()
    old, new = result["old"]["policy"], result["new"]["policy"]
    print(
        f"[Switch] held-out policy loss: current head {old:.4f}, from-to head {new:.4f}"
    )
    if not new <= old + MAX_LOSS_INCREASE:  # also when it is NaN
        raise SystemExit(
            "[Error] the from-to head is worse on the newest games. Nothing was changed. Run "
            "trainhead.py again: the run has moved on since the head was trained."
        )


def switch():
    backup = data_path(BACKUP)
    if os.path.exists(backup):
        raise SystemExit(
            f"[Error] {backup} exists, so the switch was already made. "
            "`switchhead.py back` undoes it."
        )
    if not os.path.exists(data_path(HEAD_FILE)):
        raise SystemExit(f"[Error] {HEAD_FILE} is missing. Run trainhead.py first.")
    head = torch.load(data_path(HEAD_FILE), map_location="cpu", weights_only=True)
    gen, path, state = load_run()

    old_net = torch.jit.load(path, map_location="cpu").eval()
    average = state.get("ema", state["model"])
    old_net.load_state_dict(average)
    model = join(state["model"], head["weights"])
    played = join(average, head["average"])
    op = join_optimiser(model, old_net, state["optimizer"], head["moments"])
    ema = client.make_ema(model)
    if ema is not None:
        ema.load_state_dict(played.state_dict())
    check_head(old_net, played)

    data_dir("runs")
    shutil.rmtree(backup + ".tmp", ignore_errors=True)
    os.makedirs(backup + ".tmp")
    shutil.copy2(path, backup + ".tmp")
    shutil.copy2(client.TRAINER_STATE_PATH, backup + ".tmp")
    os.rename(backup + ".tmp", backup)

    new_gen = gen + 1
    # written elsewhere first: client.py would take nets/tz_N.pt.tmp for a net
    new_path = os.path.join(backup, "new.pt")
    torch.jit.save(played, new_path)
    os.replace(new_path, data_path(f"nets/tz_{new_gen}.pt"))
    if not client.save_trainer_state(model, op, new_gen, new_gen, ema=ema):
        raise SystemExit(
            "[Error] could not write the trainer state. Run `switchhead.py back`."
        )
    print(
        f"[Switch] done: tz_{new_gen} is the trainer's latest weight average with the from-to "
        "head. Start client.py now. "
        "It must print 'Resumed training weights and optimiser'."
    )


def back():
    backup = data_path(BACKUP)
    if not os.path.exists(backup):
        raise SystemExit(f"[Error] there is no switch to undo: {backup} is missing.")
    state_name = os.path.basename(client.TRAINER_STATE_PATH)
    old_name = next(n for n in os.listdir(backup) if re.fullmatch(r"tz_\d+\.pt", n))
    gen = int(re.findall(r"\d+", old_name)[0])

    later = data_dir(new_folder(f"{BACKUP}/after_the_switch"))
    nets = data_path("nets")
    for name in os.listdir(nets):
        match = re.fullmatch(r"tz_(\d+)\.pt", name)
        if match and int(match.group(1)) > gen:
            os.replace(os.path.join(nets, name), os.path.join(later, name))
    if os.path.exists(client.TRAINER_STATE_PATH):
        shutil.copy2(client.TRAINER_STATE_PATH, os.path.join(later, state_name))
    if not os.path.exists(os.path.join(nets, old_name)):
        # copied elsewhere first: client.py would take nets/tz_N.pt.tmp for a net
        copy = shutil.copy2(os.path.join(backup, old_name), later)
        os.replace(copy, os.path.join(nets, old_name))
    write_atomically(
        client.TRAINER_STATE_PATH,
        lambda tmp: shutil.copy2(os.path.join(backup, state_name), tmp),
    )

    try:
        os.rename(backup, data_path(new_folder(UNDONE)))
    except OSError as e:
        raise SystemExit(
            f"[Error] the run is back at tz_{gen}, but {backup} could not be renamed: {e!r}. "
            "Close every window in that folder and rename it by hand, then start client.py."
        )
    print(f"[Switch] undone: the run is back at tz_{gen}. Start client.py now.")


def main(arguments):
    if arguments == ["back"]:
        back()
    elif not arguments:
        switch()
    else:
        raise SystemExit("[Error] use `switchhead.py` or `switchhead.py back`.")


if __name__ == "__main__":
    main(sys.argv[1:])
