"""trainonly.py: learning-rate schedules, checkpoint save/resume and data loading.

Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

import network
import trainonly


def scripted_net(seed, num_hidden=8):
    torch.manual_seed(seed)
    return torch.jit.script(network.TrueNetXS(num_resBlocks=1, num_hidden=num_hidden))


def toy_train_step(gen):
    """Stand-in for TrainSettings.train_step: one deterministic AdamW step."""

    def step(batch, network, optimizer, logger):
        network.train()
        value, policy = network(batch)
        loss = value.square().mean() + policy.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return step


def batches(seed):
    gen = torch.Generator().manual_seed(seed)
    return lambda: torch.randn(4, 21, 8, 8, generator=gen)


class FakeLogger:
    def __init__(self):
        self.batches = 0
        self.logged = []

    def start_batch(self):
        self.batches += 1

    def log(self, group, name, value):
        self.logged.append((group, name, value))


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            mock.patch.object(trainonly, "LR_PEAK", 1e-3),
            mock.patch.object(trainonly, "LR_FINAL", 1e-5),
            mock.patch.object(trainonly, "LR_WARMUP_STEPS", 10),
            mock.patch.object(trainonly, "LR_STEP_DROPS", (0.5, 0.75)),
            mock.patch.object(trainonly, "LR_STEP_FACTOR", 0.1),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_warmup_is_linear_to_peak(self):
        for kind in ("cosine", "step", "constant"):
            s = trainonly.make_schedule(kind, total_steps=110)
            self.assertAlmostEqual(s(0), 0.0, msg=kind)
            self.assertAlmostEqual(s(5), 0.5e-3, msg=kind)
            self.assertAlmostEqual(s(10), 1e-3, msg=kind)

    def test_cosine_decays_monotonically_to_final_at_the_last_step(self):
        s = trainonly.make_schedule("cosine", total_steps=110)
        lrs = [s(bi) for bi in range(10, 111)]
        self.assertTrue(all(a >= b for a, b in zip(lrs, lrs[1:])))
        # half-way through the decay the cosine is at the mean of peak and final
        self.assertAlmostEqual(s(60), (1e-3 + 1e-5) / 2)
        self.assertAlmostEqual(s(110), 1e-5)
        self.assertAlmostEqual(s(10_000), 1e-5)

    def test_step_drops_at_fractions_of_the_run(self):
        s = trainonly.make_schedule("step", total_steps=110)
        # drops at 50% and 75% of the 100 post-warm-up steps
        self.assertAlmostEqual(s(59), 1e-3)
        self.assertAlmostEqual(s(60), 1e-4)
        self.assertAlmostEqual(s(84), 1e-4)
        self.assertAlmostEqual(s(85), 1e-5)
        self.assertAlmostEqual(s(10_000), 1e-5)

    def test_constant_stays_at_peak(self):
        s = trainonly.make_schedule("constant", total_steps=110)
        self.assertAlmostEqual(s(11), 1e-3)
        self.assertAlmostEqual(s(10_000), 1e-3)

    def test_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            trainonly.make_schedule("linear-ish", total_steps=110)

    def test_cosine_schedule_endpoints(self):
        c = trainonly.CosineSchedule(2.0, 0.0, steps=4)
        self.assertAlmostEqual(c(0), 2.0)
        self.assertAlmostEqual(c(2), 1.0)
        self.assertAlmostEqual(c(4), 0.0)
        self.assertAlmostEqual(c(8), 0.0)

    def test_total_steps_cover_epochs_of_the_training_split(self):
        with (
            mock.patch.object(trainonly, "EPOCHS", 2.0),
            mock.patch.object(trainonly, "BATCH_SIZE", 100),
            mock.patch.object(trainonly, "TEST_FRACTION", 0.1),
        ):
            # 1000 positions -> 900 train -> 2 epochs = 1800 samples = 18 steps
            self.assertEqual(trainonly.total_steps_for(1000), 18)
            # rounds up, and a run is never empty
            self.assertEqual(trainonly.total_steps_for(1001), 19)
            self.assertEqual(trainonly.total_steps_for(1), 1)


class RunStepsTests(unittest.TestCase):
    def test_lr_is_set_from_the_schedule_before_every_step(self):
        model = scripted_net(seed=0)
        op = trainonly.create_optimizer(model)
        seen = []

        def step(batch, network, optimizer, logger):
            seen.append([g["lr"] for g in optimizer.param_groups])

        schedule = lambda bi: 0.1 * (bi + 1)
        log = FakeLogger()
        done = trainonly.run_steps(
            model, op, schedule, batches(0), step, log, start=3, stop=6
        )
        self.assertEqual(done, 6)
        self.assertEqual(log.batches, 3)
        for lrs, expected in zip(seen, (0.4, 0.5, 0.6)):
            for lr in lrs:
                self.assertAlmostEqual(lr, expected)
        logged = [v for g, n, v in log.logged if (g, n) == ("schedule", "lr")]
        self.assertEqual(len(logged), 3)
        for v, expected in zip(logged, (0.4, 0.5, 0.6)):
            self.assertAlmostEqual(v, expected)

    def test_params_finite(self):
        model = scripted_net(seed=0)
        self.assertTrue(trainonly.params_finite(model))
        with torch.no_grad():
            next(iter(model.parameters()))[0].fill_(math.nan)
        self.assertFalse(trainonly.params_finite(model))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "trainonly_state.pt")
        self.schedule = lambda bi: 1e-3 / (1 + bi)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def train(self, model, op, start, stop):
        return trainonly.run_steps(
            model,
            op,
            self.schedule,
            batches(100 + start),
            toy_train_step(None),
            FakeLogger(),
            start,
            stop,
        )

    def test_resume_continues_bit_for_bit(self):
        # straight through: 0..2 then 3..5, no restart
        straight = scripted_net(seed=0)
        straight_op = trainonly.create_optimizer(straight)
        self.train(straight, straight_op, 0, 3)
        self.train(straight, straight_op, 3, 6)

        # interrupted after step 3, resumed in a fresh process
        first = scripted_net(seed=0)
        first_op = trainonly.create_optimizer(first)
        self.train(first, first_op, 0, 3)
        self.assertTrue(
            trainonly.save_checkpoint(self.path, first, first_op, 3, total_steps=50)
        )

        resumed = scripted_net(seed=7)  # different start weights: must be overwritten
        resumed_op = trainonly.create_optimizer(resumed)
        self.assertEqual(
            trainonly.load_checkpoint(self.path, resumed, resumed_op, "cpu"), (3, 50)
        )
        self.train(resumed, resumed_op, 3, 6)

        a, b = weights(straight), weights(resumed)
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)
        sa, sb = straight_op.state_dict()["state"], resumed_op.state_dict()["state"]
        for k in sa:
            self.assertTrue(torch.equal(sa[k]["exp_avg"], sb[k]["exp_avg"]))
            self.assertTrue(torch.equal(sa[k]["step"], sb[k]["step"]))

    def assert_untouched_when_rejected(self):
        model = scripted_net(seed=0)
        op = trainonly.create_optimizer(model)
        before = weights(model)
        self.assertIsNone(trainonly.load_checkpoint(self.path, model, op, "cpu"))
        after = weights(model)
        for k in before:
            self.assertTrue(torch.equal(before[k], after[k]), k)
        self.assertEqual(op.state_dict()["state"], {})

    def test_missing_checkpoint_is_a_fresh_start(self):
        self.assert_untouched_when_rejected()

    def test_corrupt_checkpoint_is_ignored(self):
        with open(self.path, "wb") as f:
            f.write(b"not a checkpoint")
        self.assert_untouched_when_rejected()

    def test_other_architecture_is_ignored(self):
        other = scripted_net(seed=0, num_hidden=16)
        trainonly.save_checkpoint(
            self.path, other, trainonly.create_optimizer(other), 3, 50
        )
        self.assert_untouched_when_rejected()

    def test_other_version_is_ignored(self):
        model = scripted_net(seed=0)
        trainonly.save_checkpoint(
            self.path, model, trainonly.create_optimizer(model), 3, 50
        )
        state = torch.load(self.path, weights_only=True)
        state["version"] = trainonly.CHECKPOINT_VERSION + 1
        torch.save(state, self.path)
        self.assert_untouched_when_rejected()

    def test_weight_decay_constant_wins_on_resume(self):
        model = scripted_net(seed=0)
        trainonly.save_checkpoint(
            self.path, model, trainonly.create_optimizer(model), 3, 50
        )
        with mock.patch.object(trainonly, "WEIGHT_DECAY", 0.123):
            op = trainonly.create_optimizer(model)
            trainonly.load_checkpoint(self.path, model, op, "cpu")
        for g in op.param_groups:
            self.assertEqual(g["weight_decay"], 0.123)

    def test_failed_write_keeps_the_previous_checkpoint(self):
        model = scripted_net(seed=0)
        op = trainonly.create_optimizer(model)
        self.assertTrue(trainonly.save_checkpoint(self.path, model, op, 3, 50))
        with mock.patch.object(trainonly.os, "replace", side_effect=OSError("share")):
            self.assertFalse(trainonly.save_checkpoint(self.path, model, op, 9, 50))
        self.assertEqual(os.listdir(self.dir), ["trainonly_state.pt"])
        fresh = scripted_net(seed=0)
        self.assertEqual(
            trainonly.load_checkpoint(
                self.path, fresh, trainonly.create_optimizer(fresh), "cpu"
            ),
            (3, 50),
        )


class DataFileListTests(unittest.TestCase):
    def setUp(self):
        # a dot in the folder name must not cut the path (the old split(".") did)
        self.dir = os.path.join(tempfile.mkdtemp(), "run.v2", "python_client_games")
        os.makedirs(self.dir)

    def tearDown(self):
        shutil.rmtree(os.path.dirname(os.path.dirname(self.dir)))

    def touch(self, stem, exts=(".bin", ".json", ".off")):
        for ext in exts:
            open(os.path.join(self.dir, stem + ext), "w").close()

    def test_complete_files_oldest_first(self):
        self.touch("temp_games_1000000000000000000")
        self.touch("temp_games_999999999999999999")  # older, shorter number
        self.touch("temp_games_1500000000000000000")
        self.touch("temp_games_1200000000000000000", exts=(".bin", ".json"))  # partial
        open(os.path.join(self.dir, "notes.txt"), "w").close()

        self.assertEqual(
            trainonly.list_data_files(self.dir),
            [
                os.path.join(self.dir, "temp_games_999999999999999999"),
                os.path.join(self.dir, "temp_games_1000000000000000000"),
                os.path.join(self.dir, "temp_games_1500000000000000000"),
            ],
        )

    def test_empty_folder(self):
        self.assertEqual(trainonly.list_data_files(self.dir), [])


FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "kzero", "kzero_chess")


class MainTests(unittest.TestCase):
    """main() end to end on the kZero fixture file, with a tiny net."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        games = os.path.join(self.root, "python_client_games")
        os.makedirs(games)
        for ext in (".bin", ".json", ".off"):
            shutil.copy(FIXTURE + ext, os.path.join(games, "temp_games_1" + ext))
        path = lambda rel: os.path.join(self.root, rel)

        def make_dir(rel):
            os.makedirs(path(rel), exist_ok=True)
            return path(rel)

        self.checkpoint = path("experiment_nets/trainonly_state.pt")
        self.patches = [
            mock.patch.object(trainonly, "data_path", path),
            mock.patch.object(trainonly, "data_dir", make_dir),
            mock.patch.object(trainonly, "CHECKPOINT_PATH", self.checkpoint),
            mock.patch.object(
                trainonly, "LOG_EXPERIMENT_PATH", path("log_experiment.npz")
            ),
            mock.patch.object(trainonly, "BATCH_SIZE", 8),
            mock.patch.object(trainonly, "STEPS_PER_ROUND", 3),
            mock.patch.object(trainonly, "LR_WARMUP_STEPS", 2),
            mock.patch.object(
                trainonly.network,
                "TrueNet",
                lambda: network.TrueNetXS(num_resBlocks=1, num_hidden=8),
            ),
            mock.patch.object(torch.cuda, "is_available", lambda: False),
        ]
        for p in self.patches:
            p.start()
        # 7 games -> a few hundred positions; fix the run at 7 steps (3 + 3 + 1)
        trainonly_total = mock.patch.object(trainonly, "total_steps_for", lambda n: 7)
        trainonly_total.start()
        self.patches.append(trainonly_total)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.root)

    def saved_step(self):
        return torch.load(self.checkpoint, weights_only=True)["step"]

    def test_runs_to_the_end_and_resumes_after_a_crash(self):
        real_save = trainonly.save_checkpoint
        calls = []

        def crash_after_first_checkpoint(*args, **kwargs):
            calls.append(args[3])
            ok = real_save(*args, **kwargs)
            if len(calls) == 1:
                raise KeyboardInterrupt
            return ok

        with mock.patch.object(
            trainonly, "save_checkpoint", crash_after_first_checkpoint
        ):
            with self.assertRaises(KeyboardInterrupt):
                trainonly.main()
            self.assertEqual(self.saved_step(), 3)

            trainonly.main()  # resumes at step 3

        self.assertEqual(calls, [3, 6, 7])
        self.assertEqual(self.saved_step(), 7)
        nets = sorted(os.listdir(os.path.join(self.root, "experiment_nets")))
        self.assertEqual(
            nets,
            [
                "trainonly_state.pt",
                "tz_test_0.pt",
                "tz_test_1.pt",
                "tz_test_2.pt",
                "tz_test_3.pt",
            ],
        )
        log = trainonly.Logger.load(os.path.join(self.root, "log_experiment.npz"))
        self.assertEqual(int(log.curr_batch) + 1, 7)
        lrs = log.data[("schedule", "lr")].values[:7]
        self.assertAlmostEqual(float(lrs[0]), 0.0)
        self.assertAlmostEqual(float(lrs[2]), trainonly.LR_PEAK)
        self.assertLess(float(lrs[6]), float(lrs[2]))

        # a finished run does nothing more when started again
        trainonly.main()
        self.assertEqual(self.saved_step(), 7)

    def test_no_data_is_a_clean_exit(self):
        shutil.rmtree(os.path.join(self.root, "python_client_games"))
        trainonly.main()
        self.assertFalse(os.path.exists(self.checkpoint))


if __name__ == "__main__":
    unittest.main()
