"""Training rounds sized in positions, not files, in client.py.

Self-play sends small files (~25k positions) so a disconnect loses little. With
MIN_POSITIONS_PER_ROUND set, the trainer waits until that many new positions
have arrived since its last round, then trains on all of them: the sample
budget counts every new position, and the recent-data batches cover every
file since the last round. Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import os
import unittest
from unittest import mock

import client
from lib.data.file import DataFile
from lib.games import Game
from lib.logger import Logger
from lib.loop import LoopBuffer

KZERO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fixtures", "kzero", "kzero_chess"
)


class RoundAccumulatorTests(unittest.TestCase):
    def test_zero_threshold_trains_on_every_file(self):
        acc = client.RoundAccumulator(min_positions=0)
        self.assertFalse(acc.due())
        acc.add(25_000)
        self.assertTrue(acc.due())

    def test_waits_for_enough_positions_then_takes_them_all(self):
        acc = client.RoundAccumulator(min_positions=100_000)
        for _ in range(3):
            acc.add(25_000)
            self.assertFalse(acc.due())
        acc.add(25_000)
        self.assertTrue(acc.due())
        self.assertEqual(acc.take(), (100_000, 4))
        self.assertFalse(acc.due())
        self.assertEqual(acc.take(), (0, 0))

    def test_files_during_a_pending_gate_all_count(self):
        # training is blocked while a candidate awaits SPRT; files keep coming
        acc = client.RoundAccumulator(min_positions=0)
        for n in (25_000, 24_000, 26_000):
            acc.add(n)
        self.assertEqual(acc.take(), (75_000, 3))

    def test_default_threshold(self):
        self.assertEqual(client.MIN_POSITIONS_PER_ROUND, 0)


class RecentSamplerTests(unittest.TestCase):
    def loopbuf(self, n_files):
        buf = mock.Mock(test_fraction=0.2, files=[f"f{i}" for i in range(n_files)])
        return buf

    def test_one_file_uses_the_buffers_last_gen_sampler(self):
        buf = self.loopbuf(5)
        client.initialise_samplers(buf, recent_files=1)
        recent = [
            c
            for c in buf.sampler.call_args_list
            if c.kwargs["only_last_gen"] and not c.kwargs["test"]
        ]
        self.assertEqual(len(recent), 1)

    def test_several_files_sample_all_of_them(self):
        buf = self.loopbuf(5)
        with (
            mock.patch.object(client.DataGroup, "from_files") as from_files,
            mock.patch.object(client, "PositionSampler") as sampler,
        ):
            client.initialise_samplers(buf, train_batch_size=4096, recent_files=3)
        args = from_files.call_args.args
        self.assertEqual(args[1], ["f2", "f3", "f4"])
        self.assertEqual(args[2:], (0.0, 0.8))  # training part of each game list
        self.assertEqual(sampler.call_args.args[1], 4096)
        # the buffer's own last-gen training sampler is not used
        self.assertFalse(
            any(
                c.kwargs["only_last_gen"] and not c.kwargs["test"]
                for c in buf.sampler.call_args_list
            )
        )

    def test_never_more_files_than_the_buffer_holds(self):
        buf = self.loopbuf(2)
        with (
            mock.patch.object(client.DataGroup, "from_files") as from_files,
            mock.patch.object(client, "PositionSampler"),
        ):
            client.initialise_samplers(buf, recent_files=7)
        self.assertEqual(from_files.call_args.args[1], ["f0", "f1"])


class RealDataTests(unittest.TestCase):
    def test_multi_file_recent_sampler_draws_batches_from_real_files(self):
        game = Game.find("chess")
        files = [DataFile.open(game, KZERO) for _ in range(3)]
        try:
            buf = LoopBuffer(game, target_positions=10_000, test_fraction=0.2)
            log = Logger()
            for f in files:
                log.start_batch()
                buf.append(log, f)
            samplers = client.initialise_samplers(
                buf, train_batch_size=8, recent_files=2
            )
            batch = samplers[1].next_batch()
            self.assertEqual(len(batch.input_full), 8)
            for s in samplers:
                s.close()
        finally:
            for f in files:
                f.close()


class RoundBudgetTests(unittest.TestCase):
    def test_budget_counts_every_new_position(self):
        loopbuf = mock.Mock(position_count=client.MIN_BUFFER_TO_TRAIN)
        with (
            mock.patch.object(client, "plan_round", return_value=(2048, 0)) as plan,
            mock.patch.object(
                client, "initialise_samplers", return_value=(None,) * 4
            ) as samplers,
            mock.patch.object(client, "train_net"),
            mock.patch.object(client, "save_trainer_state"),
            mock.patch.object(client, "evaluate_save_and_send", return_value=None),
        ):
            client.full_train_and_send(
                model=mock.Mock(),
                starting_gen=6,
                server=None,
                loopbuf=loopbuf,
                train_settings=None,
                op=None,
                log=mock.Mock(),
                new_positions=100_000,
                new_files=4,
                batch_cap=16384,
            )
        plan.assert_called_once_with(client.round_target_samples(100_000), 16384)
        self.assertEqual(samplers.call_args.kwargs["recent_files"], 4)


if __name__ == "__main__":
    unittest.main()
