"""reusetest.py: how the settings share their samples, the live trainer's rules, resume, verdict.

Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

import client
import comparenets
import network
import reusetest

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "kzero", "kzero_chess")
FILES = 3
POSITIONS = 54 * FILES  # the fixture holds 54 positions


class ReuseCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

        def path(rel):
            return os.path.join(self.root, rel)

        def make_dir(rel):
            os.makedirs(path(rel), exist_ok=True)
            return path(rel)

        self.output = path("experiment_nets/reuse")
        self.games = make_dir("python_client_games")
        for i in range(FILES):
            self.add_file(i + 1)

        self.patch(reusetest, "data_path", path)
        self.patch(reusetest, "data_dir", make_dir)
        self.patch(reusetest, "BATCH_SIZE", 16)
        self.patch(reusetest, "EVAL_EVERY", 2)
        self.patch(reusetest, "TRAIN_CHECK_POSITIONS", 16)
        # 162 positions in blocks of 16: 0.2 -> 2 blocks, 0.5 -> 5 blocks
        self.patch(reusetest, "USES", (0.2, 0.5))
        self.patch(reusetest, "SEEDS", (0, 1))
        self.patch(comparenets, "TEST_POSITIONS", 16)
        self.patch(comparenets, "TEST_FRACTION", 0.3)

        torch.manual_seed(7)
        make_dir("experiment_nets")
        self.start = path(reusetest.START_NET)
        net = network.TrueNetXS(num_resBlocks=1, num_hidden=8)
        torch.jit.save(torch.jit.script(net), self.start)

    def patch(self, module, name, value):
        p = mock.patch.object(module, name, value)
        p.start()
        self.addCleanup(p.stop)

    def add_file(self, number):
        for ext in (".bin", ".json", ".off"):
            shutil.copy(
                FIXTURE + ext, os.path.join(self.games, f"temp_games_{number}{ext}")
            )

    def results(self):
        with open(os.path.join(self.output, "results.json")) as f:
            return json.load(f)

    def record_steps(self):
        """Run main and return, for each net trained, its (positions, lr) per step."""
        runs = {}
        keep = []
        real = reusetest.TRAIN_SETTINGS.train_step

        def spy(batch, model, op, log):
            keep.append(model)
            group = op.param_groups[0]
            runs.setdefault(id(model), []).append(
                (batch.input_full.clone(), group["lr"], group["weight_decay"])
            )
            return real(batch, model, op, log)

        with mock.patch.object(reusetest.TRAIN_SETTINGS, "train_step", spy):
            reusetest.main()
        return list(runs.values())


class TrainingTests(ReuseCase):
    def test_uses_count_every_generated_position(self):
        with mock.patch.object(reusetest, "BATCH_SIZE", 4096):
            self.assertEqual(reusetest.blocks_for(0.29, 10_000_000), 708)
            self.assertEqual(reusetest.blocks_for(2.0, 10_000_000), 4883)

    def test_steps_batches_and_samples_of_each_run(self):
        large0, small0, large1, small1 = self.record_steps()
        for run in (large0, large1):
            self.assertEqual([len(x) for x, _, _ in run], [16] * 5)
        for run in (small0, small1):
            self.assertEqual([len(x) for x, _, _ in run], [4] * 8)
        # small batches: the same samples as the first two large ones, in the same order
        for large, small in ((large0, small0), (large1, small1)):
            a = torch.cat([x for x, _, _ in large[:2]])
            b = torch.cat([x for x, _, _ in small])
            self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(large0[0][0], large1[0][0]))

    def test_learning_rate_and_decay_are_the_live_trainers(self):
        large, small, *_ = self.record_steps()
        # reference batch 2048: the square root of the batch ratio scales the first warm-up step
        first = client.LR_PEAK / client.LR_WARMUP_STEPS
        self.assertAlmostEqual(large[0][1], first * (16 / 2048) ** 0.5, places=12)
        self.assertAlmostEqual(small[0][1], first * (4 / 2048) ** 0.5, places=12)
        self.assertEqual(large[0][2], client.WEIGHT_DECAY)

    def test_every_setting_leaves_an_averaged_net_and_its_losses(self):
        reusetest.main()
        nets = os.path.join(self.output, "nets")
        expected = ["start.pt"] + [
            reusetest.net_name(label, seed)
            for label in ("0.2 uses", "0.5 uses", "0.2 uses, small batch")
            for seed in (0, 1)
        ]
        self.assertEqual(sorted(os.listdir(nets)), sorted(expected))
        x = torch.rand(2, 21, 8, 8)
        outputs = []
        for name in expected:
            _, policy = torch.jit.load(os.path.join(nets, name)).eval()(x)
            outputs.append(policy)
        for i, a in enumerate(outputs):
            for b in outputs[i + 1 :]:
                self.assertFalse(torch.equal(a, b))

        results = self.results()
        self.assertEqual(set(results["seeds"]), {"0", "1"})
        for metrics in [results["start"], *results["seeds"]["0"].values()]:
            for split in ("held_out", "training"):
                for metric in ("policy", "top1", "wdl", "value"):
                    self.assertGreaterEqual(metrics[split][metric], 0)  # not nan

    def test_a_setting_does_not_depend_on_the_longer_ones(self):
        reusetest.main()
        long = self.results()["seeds"]["0"]["0.2 uses"]
        shutil.rmtree(self.output)
        self.patch(reusetest, "USES", (0.2,))
        reusetest.main()
        self.assertEqual(self.results()["seeds"]["0"]["0.2 uses"], long)

    def test_the_saved_net_is_the_moving_average(self):
        self.patch(reusetest, "SEEDS", (0,))
        applied = []
        real = client.WeightEMA.applied

        def spy(ema, model):
            applied.append({k: v.clone() for k, v in ema.state.items()})
            return real(ema, model)

        with mock.patch.object(client.WeightEMA, "applied", spy):
            reusetest.main()
        path = os.path.join(self.output, "nets", reusetest.net_name("0.5 uses", 0))
        saved = torch.jit.load(path).state_dict()
        self.assertTrue(
            any(all(torch.equal(s[k], saved[k]) for k in saved) for s in applied)
        )


class ResumeTests(ReuseCase):
    def test_a_stopped_run_continues_to_the_same_result(self):
        reusetest.main()
        straight = self.results()
        nets = os.path.join(self.output, "nets")
        weights = {
            n: torch.jit.load(os.path.join(nets, n)).state_dict()
            for n in os.listdir(nets)
        }
        shutil.rmtree(self.output)

        real = reusetest.save_state
        for stop_at in (2, 3, 1):  # at several different points
            saves = []

            def stopping(*args):
                real(*args)
                saves.append(1)
                if len(saves) == stop_at:
                    raise KeyboardInterrupt

            with mock.patch.object(reusetest, "save_state", stopping):
                with self.assertRaises(KeyboardInterrupt):
                    reusetest.main()
        self.add_file(9)  # new games must not change a started test
        reusetest.main()
        self.assertEqual(self.results(), straight)
        for name, state in weights.items():
            again = torch.jit.load(os.path.join(nets, name)).state_dict()
            for key in state:
                self.assertTrue(torch.equal(state[key], again[key]), (name, key))

    def test_a_finished_test_does_not_train_again(self):
        reusetest.main()
        before = self.results()
        with mock.patch.object(
            reusetest.TRAIN_SETTINGS, "train_step", side_effect=AssertionError
        ):
            reusetest.main()
        self.assertEqual(self.results(), before)

    def test_a_finished_test_prints_without_its_games(self):
        reusetest.main()
        shutil.rmtree(self.games)
        with mock.patch("builtins.print") as out:
            reusetest.main()
        self.assertIn("0.5 uses", str(out.call_args_list))

    def test_a_changed_value_target_is_refused(self):
        reusetest.main()
        zero = type(reusetest.TRAIN_SETTINGS.scalar_target)(0.0)
        with mock.patch.object(reusetest.TRAIN_SETTINGS, "scalar_target", zero):
            with self.assertRaisesRegex(SystemExit, "settings"):
                reusetest.main()

    def test_a_lost_start_net_is_named_after_the_games_of_the_test(self):
        reusetest.main()
        os.remove(self.start)
        self.patch(comparenets, "MAX_POSITIONS", 54)  # now only the newest file
        self.add_file(1798000000000000000)
        with self.assertRaisesRegex(SystemExit, "before 1970"):
            reusetest.main()

    def test_changed_settings_or_start_net_are_refused(self):
        reusetest.main()
        with mock.patch.object(reusetest, "USES", (0.2, 0.7)):
            with self.assertRaisesRegex(SystemExit, "settings"):
                reusetest.main()
        with mock.patch.object(client, "LR_PEAK", 5e-4):
            with self.assertRaisesRegex(SystemExit, "settings"):
                reusetest.main()
        net = network.TrueNetXS(num_resBlocks=1, num_hidden=8)
        torch.jit.save(torch.jit.script(net), self.start)
        with self.assertRaisesRegex(SystemExit, "settings"):
            reusetest.main()

    def test_a_missing_start_net_names_the_net_to_copy(self):
        os.remove(self.start)
        with self.assertRaisesRegex(SystemExit, "reuse_start.pt.*before 1970"):
            reusetest.main()

    def test_no_games_is_a_clean_stop(self):
        shutil.rmtree(self.games)
        with self.assertRaisesRegex(SystemExit, "no usable data files"):
            reusetest.main()

    def test_the_live_run_is_left_alone(self):
        live = os.path.join(self.root, "nets")
        os.makedirs(live)
        before = sorted(os.listdir(self.games))
        reusetest.main()
        self.assertEqual(os.listdir(live), [])
        self.assertEqual(sorted(os.listdir(self.games)), before)
        self.assertEqual(
            sorted(os.listdir(self.root)),
            ["experiment_nets", "nets", "python_client_games"],
        )


class BatchTests(unittest.TestCase):
    """The batch halves until a training step fits in 85% of the GPU's memory."""

    def pick(self, bytes_per_sample, total):
        with (
            mock.patch.object(reusetest, "DEVICE", "cuda"),
            mock.patch.object(reusetest, "gpu_memory", lambda: total),
            mock.patch.object(
                client, "probe_batch", lambda model, n, device: n * bytes_per_sample
            ),
        ):
            return reusetest.pick_batch(None)

    def test_a_large_gpu_takes_run_2s_batch(self):
        self.assertEqual(self.pick(2_000_000, 16 * 10**9), 4096)

    def test_a_small_gpu_takes_half(self):
        self.assertEqual(self.pick(2_000_000, 8 * 10**9), 2048)

    def test_out_of_memory_counts_as_too_large(self):
        def probe(model, n, device):
            if n > 1024:
                raise torch.cuda.OutOfMemoryError
            return 1

        with (
            mock.patch.object(reusetest, "DEVICE", "cuda"),
            mock.patch.object(reusetest, "gpu_memory", lambda: 10**9),
            mock.patch.object(client, "probe_batch", probe),
        ):
            self.assertEqual(reusetest.pick_batch(None), 1024)

    def test_nothing_fits(self):
        with self.assertRaisesRegex(SystemExit, "memory"):
            self.pick(10**9, 10**9)


class VerdictTests(unittest.TestCase):
    """Pass: 30 Elo or more on every seed, and WDL and value loss not worse on average."""

    def verdict(self, gains, wdl=0.0, value=0.0):
        base = [{"held_out": {"wdl": 0.60, "value": 0.45}} for _ in gains]
        new = [{"held_out": {"wdl": 0.60 + wdl, "value": 0.45 + value}} for _ in gains]
        return reusetest.verdict(new, base, gains)

    def test_cases(self):
        self.assertEqual(self.verdict([30, 45]), "PASS")
        self.assertEqual(self.verdict([29, 80]), "no gain")
        self.assertEqual(self.verdict([50, 50], wdl=0.002, value=0.002), "PASS")
        self.assertEqual(self.verdict([50, 50], wdl=0.003), "value overfits")
        self.assertEqual(self.verdict([50, 50], value=0.003), "value overfits")
        self.assertEqual(self.verdict([None, None]), "no Elo yet")
        self.assertEqual(self.verdict([50, None]), "no Elo yet")


class EloTests(ReuseCase):
    def test_elo_is_read_from_the_folder_ranking(self):
        reusetest.main()
        nets = os.path.join(self.output, "nets")
        rows = ["rank,net,elo,margin95,games,score"]
        elos = {"0.2 uses": (-60, -50), "0.5 uses": (0, -10)}
        for label, pair in elos.items():
            for seed, elo in enumerate(pair):
                rows.append(f"1,{reusetest.net_name(label, seed)},{elo}.0,12.5,400,0.5")
        with open(os.path.join(nets, "elo_ranking_enginetest_100nodes.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        self.assertEqual(reusetest.elo_gains(nets, "0.5 uses"), [60.0, 40.0])
        self.assertEqual(
            reusetest.elo_gains(nets, "0.2 uses, small batch"), [None, None]
        )
        with mock.patch("builtins.print") as out:
            reusetest.main()
        text = "\n".join(str(c.args[0]) if c.args else "" for c in out.call_args_list)
        self.assertRegex(text, r"0\.5 uses .*\+60 +\+40")


class DefaultsTests(unittest.TestCase):
    def test_run_2_is_the_baseline(self):
        self.assertEqual(reusetest.BATCH_SIZE, 4096)
        self.assertEqual(reusetest.USES, (0.29, 0.6, 1.2, 2.0))
        self.assertEqual(reusetest.SEEDS, (0, 1))
        # no learning-rate drop inside the test
        samples = max(reusetest.USES) * comparenets.MAX_POSITIONS
        self.assertLess(samples, client.LR_DROP_STEPS[0] * client.BATCH_SIZE)


if __name__ == "__main__":
    unittest.main()
