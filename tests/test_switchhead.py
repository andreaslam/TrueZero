"""Run 2 can continue with the from-to policy head, and go back.

trainhead.py trains the new head on run 2's frozen net; switchhead.py puts it into the run and
`switchhead.py back` undoes that. Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

import torch

import candidates
import client
import comparenets
import network
import switchhead
import trainhead

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "kzero", "kzero_chess")
GEN = 7


def old_net(seed=0):
    torch.manual_seed(seed)
    return torch.jit.script(network.TrueNet(num_resBlocks=1, num_hidden=8))


def copy_state(state):
    return {k: v.detach().clone() for k, v in state.items()}


def is_head(key):
    return key.startswith("policyHead.") or key == "flat_to_conv"


class SwitchCase(unittest.TestCase):
    """A run at tz_7 with trainer state, as client.py leaves it, and a few saved games."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

        def path(rel):
            return os.path.join(self.root, rel)

        def make_dir(rel):
            os.makedirs(path(rel), exist_ok=True)
            return path(rel)

        self.path = path
        for module in (client, trainhead, switchhead):
            self.patch(module, "data_path", path)
            self.patch(module, "data_dir", make_dir)
        self.patch(client, "TRAINER_STATE_PATH", path("hidden/trainer_state.pt"))
        self.patch(client, "TRAINING_LOG_PATH", path("hidden/traininglog.txt"))
        self.patch(comparenets, "BATCH_SIZE", 8)
        self.patch(comparenets, "TEST_POSITIONS", 32)
        self.patch(comparenets, "TEST_FRACTION", 0.3)
        self.patch(trainhead, "STEPS", 12)
        self.patch(trainhead, "EVAL_EVERY", 6)
        for name in ("nets", "hidden", "python_client_games"):
            make_dir(name)
        for i in (1, 2):
            for ext in (".bin", ".json", ".off"):
                shutil.copy(
                    FIXTURE + ext, path(f"python_client_games/temp_games_{i}{ext}")
                )
        self.make_run()

    def patch(self, module, name, value):
        p = mock.patch.object(module, name, value)
        p.start()
        self.addCleanup(p.stop)

    def make_run(self):
        """tz_7 is the weight average of the round that made it, as in full_train_and_send."""
        self.model = old_net()
        self.op = client.create_optimizer(self.model)
        self.ema = client.make_ema(self.model)
        generator = torch.Generator().manual_seed(1)
        self.model.train()
        for _ in range(3):
            client.apply_hyperparameters(self.op, 4096)
            value, policy = self.model(torch.randn(4, 21, 8, 8, generator=generator))
            self.op.zero_grad(set_to_none=True)
            (value.square().mean() + policy.square().mean()).backward()
            self.op.step()
            self.ema.update(self.model, ref_steps=2)
        client.save_trainer_state(self.model, self.op, GEN - 1, GEN, ema=self.ema)
        with self.ema.applied(self.model):
            torch.jit.save(self.model.eval(), self.path(f"nets/tz_{GEN}.pt"))

    def files(self, folder):
        found = {}
        for base, _, names in os.walk(self.path(folder)):
            for name in names:
                full = os.path.join(base, name)
                with open(full, "rb") as f:
                    found[os.path.relpath(full, self.root)] = f.read()
        return found

    def resume(self):
        """What client.main does at a start: the newest net, then the trainer state."""
        path = client.get_model_path(client.check_net_exists("cpu", r"tz_(\d+)\.pt"))
        gen = int(re.findall(r"tz_(\d+)\.pt", path)[0])
        model = torch.jit.load(path).eval()
        played = copy_state(model.state_dict())
        ema = client.make_ema(model)
        op = client.load_trainer_state(model, gen, "cpu", ema=ema)
        return gen, model, played, op, ema

    def moments(self, model, op):
        return {name: op.state[p] for name, p in model.named_parameters()}


class TrainHeadTests(SwitchCase):
    def test_only_the_head_is_new_and_the_run_is_left_alone(self):
        before = [self.files(f) for f in ("nets", "hidden", "python_client_games")]
        trainhead.main()
        after = [self.files(f) for f in ("nets", "hidden", "python_client_games")]
        self.assertEqual(before, after)

        old = torch.jit.load(self.path(f"nets/tz_{GEN}.pt")).eval()
        new = torch.jit.load(
            self.path(f"experiment_nets/head/tz_{GEN}/from_to.pt")
        ).eval()
        x = torch.rand(5, 21, 8, 8)
        with torch.no_grad():
            self.assertTrue(torch.equal(old(x)[0], new(x)[0]))  # value, exactly
        self.assertIn("policyHead.from_to.weight", new.state_dict())
        # both nets lie in one folder, ready for folderenginetest
        self.assertEqual(
            sorted(os.listdir(self.path(f"experiment_nets/head/tz_{GEN}"))),
            ["from_to.pt", f"tz_{GEN}.pt"],
        )

    def test_a_second_training_keeps_the_first_net_and_its_ranking(self):
        # folderenginetest keeps its games by file name, so a changed net needs its own folder
        trainhead.main()
        with open(self.path(f"experiment_nets/head/tz_{GEN}/results.csv"), "w") as f:
            f.write("games")
        first = self.files(f"experiment_nets/head/tz_{GEN}")
        trainhead.main()
        self.assertEqual(first, self.files(f"experiment_nets/head/tz_{GEN}"))
        self.assertEqual(
            sorted(os.listdir(self.path(f"experiment_nets/head/tz_{GEN}_2"))),
            ["from_to.pt", f"tz_{GEN}.pt"],
        )

    def test_the_head_learns(self):
        self.patch(trainhead, "STEPS", 400)
        self.patch(trainhead, "EVAL_EVERY", 400)
        self.patch(client, "BATCH_SIZE", 8)  # the average is counted in these
        self.patch(client, "LR_WARMUP_STEPS", 1)
        self.patch(client, "LR_PEAK", 1e-2)
        # the fixture holds out only three positions, so look at training positions
        self.patch(
            comparenets.GameData,
            "test_batches",
            lambda data: [data.train_batch(seed=1, step=i) for i in range(4)],
        )
        losses = trainhead.main()
        self.assertLess(losses[-1]["policy"], losses[0]["policy"] - 0.03)

    def test_a_net_that_already_has_the_head_is_refused(self):
        torch.jit.save(
            torch.jit.script(candidates.ResNetFromTo(1, 8)), self.path("nets/tz_8.pt")
        )
        with self.assertRaisesRegex(SystemExit, "already"):
            trainhead.main()


class SwitchTests(SwitchCase):
    def setUp(self):
        super().setUp()
        trainhead.main()
        self.patch(switchhead, "MAX_LOSS_INCREASE", 100.0)  # 12 steps teach little

    def test_the_trainer_continues_with_the_new_head_and_the_old_trunk(self):
        raw = copy_state(self.model.state_dict())
        average = copy_state(self.ema.state_dict())
        old_moments = self.moments(self.model, self.op)
        switchhead.main([])

        gen, model, played, op, ema = self.resume()
        self.assertEqual(gen, GEN + 1)
        head = torch.load(self.path("experiment_nets/head/head.pt"), weights_only=True)
        for key, value in model.state_dict().items():
            if is_head(key):
                name = key.removeprefix("policyHead.")
                self.assertTrue(torch.equal(value, head["weights"][name]), key)
                expected = head["average"][name]
            else:
                self.assertTrue(torch.equal(value, raw[key]), key)
                expected = average[key]
            self.assertTrue(torch.equal(ema.state[key], expected), key)
            self.assertTrue(torch.equal(played[key], expected), key)

        # AdamW goes on: its own moments for the trunk, the offline ones for the head
        for name, moment in self.moments(model, op).items():
            for key in ("step", "exp_avg", "exp_avg_sq"):
                if is_head(name):
                    source = head["moments"][name.removeprefix("policyHead.")]
                else:
                    source = old_moments[name]
                self.assertTrue(torch.equal(moment[key], source[key]), (name, key))
        # and so does the learning rate schedule
        self.assertEqual(client.samples_trained(op), 3 * 4096)

    def test_the_resumed_trainer_can_train_and_restart(self):
        switchhead.main([])
        gen, model, _, op, ema = self.resume()
        model.train()
        value, policy = model(torch.rand(4, 21, 8, 8))
        (value.square().mean() + policy.square().mean()).backward()
        client.apply_hyperparameters(op, 2048)
        op.step()
        ema.update(model)
        client.save_trainer_state(model, op, gen, gen + 1, ema=ema)
        _, again, _, op_again, _ = self.resume()
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[key]), key)
        self.assertEqual(client.samples_trained(op_again), 3 * 4096 + 2048)

    def test_a_head_that_is_worse_than_the_old_one_changes_nothing(self):
        self.patch(switchhead, "MAX_LOSS_INCREASE", -100.0)
        before = [self.files(f) for f in ("nets", "hidden")]
        with self.assertRaisesRegex(SystemExit, "trainhead"):
            switchhead.main([])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])
        self.assertFalse(os.path.exists(self.path("runs")))

    def test_a_state_that_does_not_continue_the_newest_net_changes_nothing(self):
        shutil.copy(self.path(f"nets/tz_{GEN}.pt"), self.path("nets/tz_9.pt"))
        before = [self.files(f) for f in ("nets", "hidden")]
        with self.assertRaisesRegex(SystemExit, "trainer state"):
            switchhead.main([])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])

    def test_a_second_switch_is_refused(self):
        switchhead.main([])
        before = [self.files(f) for f in ("nets", "hidden")]
        with self.assertRaisesRegex(SystemExit, "back"):
            switchhead.main([])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])

    def test_back_restores_the_old_net_and_state_and_deletes_nothing(self):
        before = [self.files(f) for f in ("nets", "hidden")]
        switchhead.main([])
        switched = self.files("nets")[f"nets{os.sep}tz_{GEN + 1}.pt"]
        with open(self.path(f"nets/tz_{GEN + 5}.pt"), "wb") as f:
            f.write(b"a later net")
        switchhead.main(["back"])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])
        kept = self.files("runs").values()
        self.assertIn(switched, kept)
        self.assertIn(b"a later net", kept)
        self.assertEqual(self.resume()[0], GEN)
        switchhead.main([])  # and the switch can be made again
        self.assertEqual(self.resume()[0], GEN + 1)

    def test_back_deletes_nothing_when_its_last_step_failed_before(self):
        before = [self.files(f) for f in ("nets", "hidden")]
        switchhead.main([])
        switched = self.files("nets")[f"nets{os.sep}tz_{GEN + 1}.pt"]
        locked = PermissionError("a window is open in that folder")
        with mock.patch.object(switchhead.os, "rename", side_effect=locked):
            with self.assertRaisesRegex(SystemExit, "is back at tz_7"):
                switchhead.main(["back"])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])

        for name in (f"nets/tz_{GEN + 1}.pt", "hidden/trainer_state.pt"):
            with open(self.path(name), "wb") as f:
                f.write(b"trained since " + name.encode())
        switchhead.main(["back"])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])
        kept = self.files("runs").values()
        self.assertIn(switched, kept)
        self.assertIn(b"trained since nets/tz_8.pt", kept)
        self.assertIn(b"trained since hidden/trainer_state.pt", kept)

    def test_back_without_a_switch_is_refused(self):
        before = [self.files(f) for f in ("nets", "hidden")]
        with self.assertRaisesRegex(SystemExit, "no switch"):
            switchhead.main(["back"])
        self.assertEqual(before, [self.files(f) for f in ("nets", "hidden")])

    def test_the_net_sent_to_self_play_is_folded(self):
        switchhead.main([])
        model = self.resume()[1]
        sent = client.serialise_net_for_play(model)
        self.assertNotEqual(sent, client.serialise_net(model))


if __name__ == "__main__":
    unittest.main()
