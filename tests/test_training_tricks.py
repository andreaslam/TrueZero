"""Training tricks in client.py: LR schedule, weight decay and weight EMA.

Each trick is a code constant whose default reproduces the trainer as it was
before the trick existed. Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

import client
import network


# These tests check the mechanisms, so they pin the values the expectations are stated for
# instead of following the settings of the current run (tests/test_run2.py checks those).
_PINNED = {
    "LR_PEAK": 1e-3,
    "LR_WARMUP_STEPS": 0,
    "LR_DROP_STEPS": (),
    "LR_DROP_FACTOR": 0.1,
    "WEIGHT_DECAY": 1e-4,
    "EMA_DECAY": None,
    "MIN_BATCHES_PER_ROUND": 2,
}
_patches = [mock.patch.object(client, k, v) for k, v in _PINNED.items()]


def setUpModule():
    for p in _patches:
        p.start()


def tearDownModule():
    for p in _patches:
        p.stop()


def scripted_net(seed, num_hidden=8):
    torch.manual_seed(seed)
    return torch.jit.script(network.TrueNetXS(num_resBlocks=1, num_hidden=num_hidden))


def one_step(model, op, seed=0):
    gen = torch.Generator().manual_seed(seed)
    model.train()
    x = torch.randn(4, 21, 8, 8, generator=gen)
    value, policy = model(x)
    loss = value.square().mean() + policy.square().mean()
    op.zero_grad(set_to_none=True)
    loss.backward()
    op.step()


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def assert_same(test, a, b):
    test.assertEqual(set(a), set(b))
    for k in a:
        test.assertTrue(torch.equal(a[k], b[k]), k)


class LrScheduleTests(unittest.TestCase):
    def test_default_is_the_old_constant_lr(self):
        for step in (0, 1, 10, 10_000, 10_000_000):
            self.assertEqual(client.lr_at_step(step), 1e-3)

    @mock.patch.object(client, "LR_WARMUP_STEPS", 4)
    def test_warm_up_is_linear_and_never_zero(self):
        lrs = [client.lr_at_step(s) for s in range(6)]
        expected = [0.25e-3, 0.5e-3, 0.75e-3, 1e-3, 1e-3, 1e-3]
        for got, want in zip(lrs, expected):
            self.assertAlmostEqual(got, want, places=12)

    @mock.patch.object(client, "LR_DROP_STEPS", (100, 200))
    @mock.patch.object(client, "LR_DROP_FACTOR", 0.1)
    def test_drops_multiply_at_each_threshold(self):
        self.assertAlmostEqual(client.lr_at_step(99), 1e-3, places=12)
        self.assertAlmostEqual(client.lr_at_step(100), 1e-4, places=12)
        self.assertAlmostEqual(client.lr_at_step(199), 1e-4, places=12)
        self.assertAlmostEqual(client.lr_at_step(200), 1e-5, places=12)


class HyperparameterTests(unittest.TestCase):
    def setUp(self):
        self.model = scripted_net(0)

    def test_step_count_comes_from_adamw_and_survives_a_round_trip(self):
        op = client.create_optimizer(self.model)
        self.assertEqual(client.optimizer_step_count(op), 0)
        for i in range(3):
            one_step(self.model, op, seed=i)
        self.assertEqual(client.optimizer_step_count(op), 3)

        op2 = client.create_optimizer(self.model)
        op2.load_state_dict(op.state_dict())
        self.assertEqual(client.optimizer_step_count(op2), 3)

    def test_defaults_leave_the_old_lr_and_weight_decay(self):
        op = client.create_optimizer(self.model)
        client.apply_hyperparameters(op)
        for group in op.param_groups:
            self.assertEqual(group["lr"], 1e-3)
            self.assertEqual(group["weight_decay"], 1e-4)

    def test_new_constants_override_values_restored_from_a_checkpoint(self):
        # A resumed AdamW gets lr and weight decay back from its state_dict;
        # a changed constant must still win.
        op = client.create_optimizer(self.model)
        one_step(self.model, op)
        saved = op.state_dict()

        with (
            mock.patch.object(client, "WEIGHT_DECAY", 0.01),
            mock.patch.object(client, "LR_DROP_STEPS", (1,)),
        ):
            op2 = client.create_optimizer(self.model)
            op2.load_state_dict(saved)
            client.apply_hyperparameters(op2)
            for group in op2.param_groups:
                self.assertEqual(group["weight_decay"], 0.01)
                self.assertAlmostEqual(group["lr"], 1e-4, places=12)


class FakeSampler:
    def __init__(self):
        self.closed = False

    def next_batch(self):
        return object()

    def close(self):
        self.closed = True


class RecordingSettings:
    """Stands in for TrainSettings: records the LR of each step and takes it."""

    def __init__(self):
        self.lrs = []

    def train_step(self, batch, network, optimizer, logger):
        self.lrs.append(optimizer.param_groups[0]["lr"])
        one_step(network, optimizer, seed=len(self.lrs))


class TrainLoopTests(unittest.TestCase):
    def setUp(self):
        self.model = scripted_net(0)
        self.op = client.create_optimizer(self.model)
        self.log = mock.Mock()

    @mock.patch.object(client, "LR_WARMUP_STEPS", 4)
    def test_train_net_sets_the_scheduled_lr_before_every_step(self):
        settings = RecordingSettings()
        client.train_net(
            model=self.model,
            train_settings=settings,
            op=self.op,
            log=self.log,
            train_sampler=FakeSampler(),
            recent_train_sampler=FakeSampler(),
            num_steps_training=3,
        )
        client.train_startup(
            model=self.model,
            train_settings=settings,
            op=self.op,
            log=self.log,
            train_sampler=FakeSampler(),
            num_steps_training=3,
        )
        expected = [client.lr_at_step(s) for s in range(6)]
        for got, want in zip(settings.lrs, expected):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(len(settings.lrs), 6)

    def test_ema_is_updated_after_every_step(self):
        ema = mock.Mock()
        client.train_net(
            model=self.model,
            train_settings=RecordingSettings(),
            op=self.op,
            log=self.log,
            train_sampler=FakeSampler(),
            recent_train_sampler=FakeSampler(),
            num_steps_training=3,
            ema=ema,
        )
        client.train_startup(
            model=self.model,
            train_settings=RecordingSettings(),
            op=self.op,
            log=self.log,
            train_sampler=FakeSampler(),
            num_steps_training=2,
            ema=ema,
        )
        self.assertEqual(ema.update.call_count, 5)
        for call in ema.update.call_args_list:
            self.assertIs(call.args[0], self.model)


class WeightEmaTests(unittest.TestCase):
    def setUp(self):
        self.model = scripted_net(0)
        self.op = client.create_optimizer(self.model)

    def test_disabled_by_default(self):
        self.assertIsNone(client.make_ema(self.model))

    @mock.patch.object(client, "EMA_DECAY", 0.9)
    def test_make_ema_starts_at_the_current_weights(self):
        ema = client.make_ema(self.model)
        assert_same(self, ema.state_dict(), weights(self.model))

    def test_update_is_an_exponential_average_and_copies_counters(self):
        ema = client.WeightEMA(self.model, decay=0.9)
        before = weights(self.model)
        one_step(self.model, self.op)  # train mode: BN statistics move too
        after = weights(self.model)

        ema.update(self.model)
        avg = ema.state_dict()
        for k, v in after.items():
            if v.is_floating_point():
                torch.testing.assert_close(avg[k], 0.9 * before[k] + 0.1 * v)
            else:
                self.assertTrue(torch.equal(avg[k], v), k)  # num_batches_tracked
        # the average is a copy, not a view of the live weights
        self.assertFalse(any(avg[k] is v for k, v in self.model.state_dict().items()))

    def test_applied_swaps_in_the_average_and_restores_raw_weights(self):
        ema = client.WeightEMA(self.model, decay=0.5)
        one_step(self.model, self.op)
        ema.update(self.model)
        raw = weights(self.model)

        with ema.applied(self.model):
            assert_same(self, weights(self.model), ema.state_dict())
        assert_same(self, weights(self.model), raw)

        with self.assertRaises(RuntimeError):
            with ema.applied(self.model):
                raise RuntimeError("boom")
        assert_same(self, weights(self.model), raw)


class EmaCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "trainer_state.pt")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_ema_round_trips_through_the_trainer_state(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        ema = client.WeightEMA(model, decay=0.5)
        one_step(model, op)
        ema.update(model)
        self.assertTrue(
            client.save_trainer_state(model, op, 5, 6, path=self.path, ema=ema)
        )

        fresh = scripted_net(1)
        fresh_ema = client.WeightEMA(fresh, decay=0.5)
        client.load_trainer_state(fresh, 6, "cpu", path=self.path, ema=fresh_ema)
        assert_same(self, fresh_ema.state_dict(), ema.state_dict())
        assert_same(self, weights(fresh), weights(model))

    def test_checkpoint_without_ema_starts_the_average_at_the_restored_weights(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        one_step(model, op)
        client.save_trainer_state(model, op, 5, 6, path=self.path)

        fresh = scripted_net(1)
        fresh_ema = client.WeightEMA(fresh, decay=0.5)
        client.load_trainer_state(fresh, 6, "cpu", path=self.path, ema=fresh_ema)
        assert_same(self, fresh_ema.state_dict(), weights(model))


class CandidateUsesEmaTests(unittest.TestCase):
    """The candidate saved, evaluated and sent is the average; training goes on raw."""

    def test_full_train_and_send_saves_and_sends_the_average(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        ema = client.WeightEMA(model, decay=0.5)
        one_step(model, op)
        ema.update(model)
        raw = weights(model)
        seen = {}

        def fake_save(m, gen):
            seen["saved"] = weights(m)
            return "candidate.pt"

        def fake_send(path, m, server):
            seen["sent"] = weights(m)
            return True

        def fake_test(m, *args):
            seen["tested"] = weights(m)

        loopbuf = mock.Mock(position_count=client.MIN_BUFFER_TO_TRAIN)
        with (
            mock.patch.object(client, "initialise_samplers", return_value=(None,) * 4),
            mock.patch.object(client, "train_net"),
            mock.patch.object(client, "save_trainer_state"),
            mock.patch.object(client, "test_net", side_effect=fake_test),
            mock.patch.object(client, "save_candidate_net", side_effect=fake_save),
            mock.patch.object(client, "send_new_net", side_effect=fake_send),
        ):
            result = client.full_train_and_send(
                model=model,
                starting_gen=6,
                server=None,
                loopbuf=loopbuf,
                train_settings=None,
                op=op,
                log=mock.Mock(),
                new_positions=0,
                ema=ema,
            )

        self.assertEqual(result, "candidate.pt")
        for key in ("saved", "sent", "tested"):
            assert_same(self, seen[key], ema.state_dict())
        assert_same(self, weights(model), raw)


if __name__ == "__main__":
    unittest.main()
