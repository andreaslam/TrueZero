"""comparenets.py: identical batches for every net, a fixed held-out set, resume, verdict.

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

import candidates
import comparenets
import network
from lib.data.group import split_index

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "kzero", "kzero_chess")

DEFAULT_NETS = comparenets.NETS


def tiny(hidden):
    return lambda: network.TrueNetXS(num_resBlocks=1, num_hidden=hidden)


class CompareCase(unittest.TestCase):
    """A folder with copies of the seven-game KZero fixture, and tiny nets."""

    FILES = 3

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.games = os.path.join(self.root, "python_client_games")
        os.makedirs(self.games)
        for i in range(self.FILES):
            self.add_file(i + 1)

        def path(rel):
            return os.path.join(self.root, rel)

        def make_dir(rel):
            os.makedirs(path(rel), exist_ok=True)
            return path(rel)

        self.output = path("experiment_nets/compare")
        self.patch("data_path", path)
        self.patch("data_dir", make_dir)
        self.patch("BATCH_SIZE", 8)
        self.patch("TEST_POSITIONS", 16)
        self.patch("TEST_FRACTION", 0.3)  # 7 games a file -> the last 3 are held out
        self.patch("EVAL_EVERY", 2)
        self.patch("LR_WARMUP_STEPS", 2)
        self.patch("SPEED_BATCH", 4)
        self.patch("SPEED_REPS", 1)
        self.patch("SEEDS", (0, 1))
        self.patch("total_steps_for", lambda positions: 5)
        self.patch("BASELINE", "a")
        self.patch(
            "NETS",
            {
                "a": comparenets.Candidate(tiny(8), 1e-3),
                "b": comparenets.Candidate(tiny(4), 1e-3),
            },
        )

    def patch(self, name, value):
        p = mock.patch.object(comparenets, name, value)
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


class DataTests(CompareCase):
    def open_data(self):
        data = comparenets.GameData(comparenets.list_data_files(self.games))
        self.addCleanup(data.close)
        return data

    def keys(self, group, indices):
        out = set()
        for i in indices:
            outer, inner = split_index(int(i), group._cum_len_position)
            position = group._sim_views[outer].positions[inner]
            out.add((outer, position.file_pi, position.simulation.index))
        return out

    def test_training_and_held_out_games_never_overlap(self):
        data = self.open_data()
        train = self.keys(data.train, range(len(data.train.positions)))
        test = self.keys(data.test, range(len(data.test.positions)))
        self.assertTrue(train and test)
        self.assertFalse({(f, g) for f, _, g in train} & {(f, g) for f, _, g in test})

    def test_held_out_set_is_fixed_distinct_and_has_no_final_positions(self):
        a = [b for b in self.open_data().test_batches()]
        b = [b for b in self.open_data().test_batches()]
        self.assertEqual(sum(len(x) for x in a), 16)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x.input_full, y.input_full))
            self.assertFalse(x.is_final.any())
        indices = self.open_data().test_indices
        self.assertEqual(len(set(indices)), len(indices))

    def test_a_small_held_out_split_is_used_whole(self):
        self.patch("TEST_POSITIONS", 10_000)
        data = self.open_data()
        finals = sum(p.is_final for p in data.test.positions)
        self.assertEqual(len(data.test_indices), len(data.test.positions) - finals)

    def test_a_training_batch_depends_only_on_seed_and_step(self):
        data = self.open_data()
        first = data.train_batch(seed=0, step=3)
        again = self.open_data().train_batch(seed=0, step=3)
        self.assertEqual(len(first), 8)
        self.assertFalse(first.is_final.any())
        self.assertTrue(torch.equal(first.input_full, again.input_full))
        self.assertTrue(torch.equal(first.policy_values, again.policy_values))
        other_step = data.train_batch(seed=0, step=4)
        other_seed = data.train_batch(seed=1, step=3)
        for other in (other_step, other_seed):
            self.assertFalse(torch.equal(first.file_pi, other.file_pi))

    def test_newest_files_win_when_there_are_too_many(self):
        self.patch("MAX_POSITIONS", 100)  # 54 positions a file: two files reach 100
        names = [os.path.basename(p) for p in comparenets.choose_files(self.games)]
        self.assertEqual(names, ["temp_games_2", "temp_games_3"])


class MainTests(CompareCase):
    def test_every_net_trains_on_the_same_batches(self):
        seen = {}
        real = comparenets.TRAIN_SETTINGS.train_step

        def spy(batch, model, op, log):
            seen.setdefault(id(model), []).append(id(batch))
            keep.append((batch, model))
            return real(batch, model, op, log)

        keep = []
        with mock.patch.object(comparenets.TRAIN_SETTINGS, "train_step", spy):
            comparenets.main()
        self.assertEqual(
            len(seen), 6
        )  # 2 nets in the speed test, then 2 nets x 2 seeds
        _, _, a0, b0, a1, b1 = seen.values()
        self.assertEqual(len(a0), 5)
        self.assertEqual(a0, b0)
        self.assertEqual(a1, b1)

    def test_results_and_nets_are_written_and_the_run_is_left_alone(self):
        live = {
            "nets/tz_1.pt": b"net",
            "log.npz": b"log",
            "hidden/trainer_state.pt": b"state",
        }
        for rel, content in live.items():
            path = os.path.join(self.root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(content)
        before = sorted(os.listdir(self.games))

        comparenets.main()

        for rel, content in live.items():
            with open(os.path.join(self.root, rel), "rb") as f:
                self.assertEqual(f.read(), content)
        self.assertEqual(sorted(os.listdir(self.games)), before)
        self.assertEqual(
            sorted(os.listdir(self.root)),
            ["experiment_nets", "hidden", "log.npz", "nets", "python_client_games"],
        )
        results = self.results()
        self.assertEqual(set(results["seeds"]), {"0", "1"})
        for by_net in results["seeds"].values():
            for name in ("a", "b"):
                history = by_net[name]
                self.assertEqual([h["step"] for h in history], [2, 4, 5])
                for h in history:
                    for metric in ("policy", "top1", "wdl", "value"):
                        self.assertTrue(h[metric] == h[metric], metric)  # not nan
        for name in ("a", "b"):
            for seed in (0, 1):
                net = torch.jit.load(
                    os.path.join(self.output, comparenets.net_file(name, seed))
                )
                value, policy = net(torch.rand(2, 21, 8, 8))
                self.assertEqual(policy.shape, (2, 1880))

    def test_a_stopped_run_continues_to_the_same_result(self):
        comparenets.main()
        straight = self.results()
        shutil.rmtree(self.output)

        real = comparenets.save_state
        saves = []

        def stop_after_second_save(*args):
            real(*args)
            saves.append(1)
            if len(saves) == 2:
                raise KeyboardInterrupt

        with mock.patch.object(comparenets, "save_state", stop_after_second_save):
            with self.assertRaises(KeyboardInterrupt):
                comparenets.main()
            # new games from the live run must not change a started comparison
            self.add_file(9)
            comparenets.main()
        self.assertEqual(self.results()["seeds"], straight["seeds"])

    def test_a_finished_run_does_not_train_again(self):
        comparenets.main()
        before = self.results()
        with mock.patch.object(
            comparenets.TRAIN_SETTINGS, "train_step", side_effect=AssertionError
        ):
            comparenets.main()
        self.assertEqual(self.results(), before)

    def test_changed_settings_or_missing_games_are_refused(self):
        comparenets.main()
        with mock.patch.object(comparenets, "BATCH_SIZE", 4):
            with self.assertRaisesRegex(SystemExit, "settings"):
                comparenets.main()
        os.remove(os.path.join(self.games, "temp_games_2.bin"))
        with self.assertRaisesRegex(SystemExit, "temp_games_2"):
            comparenets.main()

    def test_changed_losses_or_architecture_are_refused(self):
        comparenets.main()
        with mock.patch.object(comparenets.TRAIN_SETTINGS, "policy_weight", 5):
            with self.assertRaisesRegex(SystemExit, "settings"):
                comparenets.main()
        comparenets.NETS["b"] = comparenets.Candidate(tiny(16), 1e-3)
        with self.assertRaisesRegex(SystemExit, "settings"):
            comparenets.main()

    def test_no_games_is_a_clean_stop(self):
        shutil.rmtree(self.games)
        with self.assertRaisesRegex(SystemExit, "no usable data files"):
            comparenets.main()

    def test_a_diverged_net_stops_the_run_and_names_it(self):
        def broken():
            net = tiny(4)()
            with torch.no_grad():
                next(net.parameters()).fill_(float("nan"))
            return net

        comparenets.NETS["b"] = comparenets.Candidate(broken, 1e-3)
        with self.assertRaisesRegex(SystemExit, "b"):
            comparenets.main()
        self.assertFalse(os.path.exists(os.path.join(self.output, "state_0.pt")))


class SmallPiecesTests(CompareCase):
    """The Chessformer trains on pieces of each batch, because a whole one needs ~14 GB."""

    def chessformer(self):
        torch.manual_seed(0)
        return candidates.Chessformer(d_model=16, depth=1, heads=2, d_ff=16)

    def test_pieces_give_the_update_of_the_whole_batch(self):
        data = comparenets.GameData(comparenets.list_data_files(self.games))
        self.addCleanup(data.close)
        batch = data.train_batch(seed=0, step=0)  # 8 positions: pieces of 3, 3 and 2
        # low enough that the gradient is clipped
        clip = mock.patch.object(comparenets.TRAIN_SETTINGS, "clip_norm", 0.5)
        clip.start()
        self.addCleanup(clip.stop)
        after = []
        for pieces_of in (8, 3):
            net = self.chessformer()
            # plain SGD shows the clipped gradient itself; AdamW would hide its scale
            op = torch.optim.SGD(net.parameters(), lr=1.0)
            comparenets.train_step(batch, net, op, pieces_of, comparenets.Metrics())
            after.append(dict(net.named_parameters()))
        start = dict(self.chessformer().named_parameters())
        moved = [key for key in start if not torch.equal(start[key], after[0][key])]
        self.assertGreater(len(moved), len(start) // 2)
        for key in start:
            self.assertTrue(
                torch.allclose(after[0][key], after[1][key], atol=1e-5), key
            )

    def test_a_net_with_batch_norm_is_never_split(self):
        # batch norm would see other statistics, so the update would change
        comparenets.NETS["b"] = comparenets.Candidate(tiny(4), 1e-3, train_piece=4)
        with self.assertRaisesRegex(SystemExit, "b.*batch norm"):
            comparenets.main()

    def test_the_default_nets(self):
        defaults = {name: c.train_piece for name, c in DEFAULT_NETS.items()}
        self.assertEqual(
            defaults,
            {
                "ResNet (run 2)": None,
                "ResNet + from-to head": None,
                "Chessformer": 256,
            },
        )

    def test_a_net_that_does_not_fit_stops_the_speed_test_with_its_name(self):
        class TooBig(network.TrueNetXS):
            def forward(self, x):
                if self.training:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
                return super().forward(x)

        comparenets.NETS["b"] = comparenets.Candidate(TooBig, 1e-3)
        with mock.patch.object(torch.jit, "script", lambda net: net):
            with self.assertRaisesRegex(SystemExit, "b does not fit"):
                comparenets.main()
        self.assertFalse(os.path.exists(os.path.join(self.output, "results.json")))

    def test_expected_hours(self):
        self.patch("total_steps_for", lambda positions: 1000)
        self.patch("BATCH_SIZE", 3600)
        speed = {
            "a": {"train_samples_per_s": 1000.0},
            "b": {"train_samples_per_s": 500.0},
        }
        # 2 seeds x 3.6M samples: 1 h a seed for a, 2 h for b
        self.assertAlmostEqual(comparenets.expected_hours(speed, 1), 6.0)


class VerdictTests(unittest.TestCase):
    """Pass: policy loss at least 0.02 lower on every seed, WDL loss not worse on average."""

    def verdict(self, *pairs):
        base = [{"policy": 2.0, "wdl": 0.60} for _ in pairs]
        new = [{"policy": 2.0 + dp, "wdl": 0.60 + dw} for dp, dw in pairs]
        return comparenets.passes(new, base)

    def test_clear_win(self):
        self.assertTrue(self.verdict((-0.03, -0.01), (-0.05, 0.0)))

    def test_exactly_at_the_limit(self):
        self.assertTrue(self.verdict((-0.02, 0.0), (-0.02, 0.0)))

    def test_one_seed_short_of_the_limit(self):
        self.assertFalse(self.verdict((-0.03, 0.0), (-0.019, 0.0)))

    def test_worse_wdl(self):
        self.assertFalse(self.verdict((-0.03, 0.01), (-0.03, 0.01)))

    def test_wdl_inside_the_tolerance(self):
        self.assertTrue(self.verdict((-0.03, 0.001), (-0.03, 0.002)))


class DefaultsTests(unittest.TestCase):
    def test_the_three_nets(self):
        self.assertEqual(
            list(comparenets.NETS),
            ["ResNet (run 2)", "ResNet + from-to head", "Chessformer"],
        )
        self.assertIn(comparenets.BASELINE, comparenets.NETS)
        self.assertIsInstance(
            comparenets.NETS[comparenets.BASELINE].make(), network.TrueNet
        )

    def test_losses_are_the_live_trainers(self):
        s = comparenets.TRAIN_SETTINGS
        self.assertEqual(
            (s.value_weight, s.wdl_weight, s.moves_left_weight, s.policy_weight),
            (1.0, 1.0, 0.1, 1),
        )
        self.assertTrue(s.mask_policy)


if __name__ == "__main__":
    unittest.main()
