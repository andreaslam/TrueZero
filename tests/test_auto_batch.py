"""Automatic training batch size in client.py.

The trainer picks the largest power-of-two batch that fits a share of the GPU's
memory, but only uses a batch that a round's sample budget fills at least
MIN_BATCHES_PER_ROUND times, so the samples per position stay as configured.
The LR scales with sqrt(batch / BATCH_SIZE) (Adam square-root rule) and the
schedule and EMA are counted in reference batches of BATCH_SIZE samples. Run
from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import math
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


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class LargestFittingBatchTests(unittest.TestCase):
    def test_doubles_up_to_the_largest_that_fits(self):
        self.assertEqual(client.largest_fitting_batch(lambda b: b <= 8192), 8192)

    def test_never_exceeds_the_maximum(self):
        self.assertEqual(
            client.largest_fitting_batch(lambda b: True), client.AUTO_BATCH_MAX
        )

    def test_falls_back_to_the_reference_batch(self):
        self.assertEqual(client.largest_fitting_batch(lambda b: False), 2048)

    def test_cpu_and_disabled_use_the_reference_batch(self):
        model = scripted_net(0)
        self.assertEqual(client.memory_batch_cap(model, "cpu"), 2048)
        with mock.patch.object(client, "AUTO_BATCH_SIZE", False):
            self.assertEqual(client.memory_batch_cap(model, "cuda"), 2048)


class ProbeTests(unittest.TestCase):
    def test_probe_leaves_weights_statistics_and_grads_untouched(self):
        model = scripted_net(0)
        before = weights(model)
        client.probe_batch(model, 16, "cpu")
        after = weights(model)
        for k in before:
            self.assertTrue(torch.equal(before[k], after[k]), k)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


class PlanRoundTests(unittest.TestCase):
    def test_normal_file_keeps_todays_samples(self):
        # 25k positions * 0.15 / 0.5 = 7,500 samples, raised to the floor of
        # MIN_TRAINING_STEPS reference batches: 8,192, filled twice by 4096.
        target = client.round_target_samples(25_000)
        self.assertEqual(target, 8192)
        self.assertEqual(client.plan_round(target, cap=16384), (4096, 2))
        self.assertEqual(client.plan_round(target, cap=2048), (2048, 4))

    def test_large_budget_uses_the_largest_batch_it_fills_twice(self):
        self.assertEqual(client.plan_round(120_000, cap=16384), (16384, 7))
        self.assertEqual(client.plan_round(30_000, cap=16384), (8192, 3))

    def test_startup_bootstrap(self):
        target = client.STARTUP_TRAINING_STEPS * client.BATCH_SIZE  # 32,768
        self.assertEqual(client.plan_round(target, cap=16384), (16384, 2))
        self.assertEqual(client.plan_round(target, cap=2048), (2048, 16))

    def test_samples_trained_matches_the_budget_to_within_one_batch(self):
        for target in (8192, 30_000, 120_000, 1_000_000):
            batch, steps = client.plan_round(target, cap=16384)
            self.assertLessEqual(batch * steps, target)
            self.assertGreater(batch * (steps + 1), target)


class ScaledHyperparameterTests(unittest.TestCase):
    def test_lr_scales_with_sqrt_batch_and_samples_are_counted(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        client.apply_hyperparameters(op, batch_size=8192)
        self.assertAlmostEqual(op.param_groups[0]["lr"], 2e-3, places=12)
        self.assertEqual(client.samples_trained(op), 8192)

    @mock.patch.object(client, "LR_DROP_STEPS", (4,))
    def test_schedule_counts_reference_batches(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        client.apply_hyperparameters(op, batch_size=8192)  # reference steps 0..3
        client.apply_hyperparameters(op, batch_size=8192)  # reference step 4
        self.assertAlmostEqual(op.param_groups[0]["lr"], 2e-4, places=12)

    def test_samples_survive_a_checkpoint_round_trip(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        client.apply_hyperparameters(op, batch_size=4096)
        op2 = client.create_optimizer(model)
        op2.load_state_dict(op.state_dict())
        self.assertEqual(client.samples_trained(op2), 4096)

    def test_ema_decay_is_per_reference_batch(self):
        model = scripted_net(0)
        ema = client.WeightEMA(model, decay=0.9)
        start = weights(model)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        ema.update(model, ref_steps=4.0)
        d = 0.9**4
        name, p = next(iter(model.named_parameters()))
        torch.testing.assert_close(
            ema.state_dict()[name], d * start[name] + (1 - d) * p.detach()
        )


class FakeSampler:
    def next_batch(self):
        return object()

    def close(self):
        pass


class RecordingSettings:
    def __init__(self):
        self.lrs = []

    def train_step(self, batch, network, optimizer, logger):
        self.lrs.append(optimizer.param_groups[0]["lr"])


class LoopBatchTests(unittest.TestCase):
    def test_train_net_passes_the_batch_to_lr_and_ema(self):
        model = scripted_net(0)
        op = client.create_optimizer(model)
        ema = mock.Mock()
        settings = RecordingSettings()
        client.train_net(
            model=model,
            train_settings=settings,
            op=op,
            log=mock.Mock(),
            train_sampler=FakeSampler(),
            recent_train_sampler=FakeSampler(),
            num_steps_training=2,
            ema=ema,
            batch_size=8192,
        )
        self.assertEqual(settings.lrs, [2e-3, 2e-3])
        self.assertEqual(client.samples_trained(op), 16384)
        for call in ema.update.call_args_list:
            self.assertEqual(call.kwargs["ref_steps"], 4.0)

    def test_train_samplers_use_the_round_batch_and_test_samplers_the_reference(self):
        loopbuf = mock.Mock()
        client.initialise_samplers(loopbuf, train_batch_size=8192)
        sizes = [
            (c.kwargs["test"], c.kwargs["batch_size"])
            for c in loopbuf.sampler.call_args_list
        ]
        self.assertEqual(
            sorted(sizes), [(False, 8192), (False, 8192), (True, 2048), (True, 2048)]
        )


class DefaultsTests(unittest.TestCase):
    def test_auto_batch_is_on(self):
        self.assertTrue(client.AUTO_BATCH_SIZE)
        self.assertTrue(math.log2(client.AUTO_BATCH_MAX).is_integer())
        self.assertGreaterEqual(client.MIN_BATCHES_PER_ROUND, 2)


if __name__ == "__main__":
    unittest.main()
