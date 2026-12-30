"""The net sent to self-play has BatchNorm folded in, gives the same answers, and is only a copy.

Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import io
import json
import unittest
from unittest import mock

import network
import torch

import client


def trained_like_net():
    """A small net whose BatchNorm statistics and weights are far from their initial values."""
    torch.manual_seed(1)
    net = network.TrueNet(num_resBlocks=2, num_hidden=16)
    net.train()
    with torch.no_grad():
        for _ in range(5):
            net(3 * torch.rand(32, 21, 8, 8))
        for module in net.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.weight.mul_(1.7).add_(0.1)
                module.bias.add_(0.3)
    return torch.jit.script(net).eval()


def norms(model):
    return str(model.inlined_graph).count("aten::batch_norm")


class Server:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(json.loads(json.dumps(message)))

    def net(self):
        data = bytes(self.sent[-1]["NewNetworkData"])
        return torch.jit.load(io.BytesIO(data))


class FoldBatchNormTests(unittest.TestCase):
    def setUp(self):
        self.net = trained_like_net()
        self.server = Server()

    def send(self):
        self.assertTrue(client.send_net_in_bytes(self.net, self.server, force=True))
        return self.server.net()

    def assert_same_outputs(self, a, b):
        x = torch.rand(64, 21, 8, 8)
        with torch.no_grad():
            for out_a, out_b in zip(a(x), b(x)):
                torch.testing.assert_close(out_a, out_b, atol=1e-4, rtol=1e-4)

    def test_sent_net_is_folded_and_gives_the_same_outputs(self):
        sent = self.send()
        # left: the first one of each block and the last of the tower, which follow a sum
        self.assertEqual((norms(self.net), norms(sent)), (8, 3))
        self.assertEqual(list(sent.parameters()), [], "main tells a folded net by this")
        self.assert_same_outputs(self.net, sent)

    def test_the_trainers_net_is_untouched(self):
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        grads = [p.requires_grad for p in self.net.parameters()]
        self.send()
        after = self.net.state_dict()
        self.assertEqual(before.keys(), after.keys())
        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]), name)
        self.assertEqual(norms(self.net), 8)
        self.assertEqual(grads, [p.requires_grad for p in self.net.parameters()])

    def test_same_net_gives_the_same_bytes(self):
        # the server recognises a net that is sent again by its bytes
        self.send()
        self.send()
        self.assertEqual(self.server.sent[0], self.server.sent[1])

    def test_a_folded_net_that_answers_differently_is_not_sent(self):
        wrong = trained_like_net()
        with torch.no_grad():
            for p in wrong.parameters():
                p.mul_(1.5)
        with mock.patch.object(torch.jit, "freeze", lambda _: torch.jit.script(wrong)):
            self.assert_same_outputs(self.net, self.send())

    def test_nan_outputs_are_not_sent(self):
        broken = trained_like_net()
        with torch.no_grad():
            for p in broken.parameters():
                p.fill_(float("nan"))
        with mock.patch.object(torch.jit, "freeze", lambda _: broken):
            self.assert_same_outputs(self.net, self.send())

    def test_if_folding_fails_the_net_is_sent_as_it_is(self):
        with mock.patch.object(torch.jit, "freeze", side_effect=RuntimeError("no")):
            sent = self.send()
        self.assertEqual(norms(sent), 8)
        self.assert_same_outputs(self.net, sent)


@unittest.skipUnless(torch.backends.mps.is_available(), "needs an MPS device")
class HalfPrecisionTests(unittest.TestCase):
    """On MPS the sent net also holds a half-precision copy, which half-precision input selects."""

    def setUp(self):
        self.net = trained_like_net().to("mps")
        self.x = client.sample_positions(64, "mps")

    def sent(self):
        data = client.serialise_net_for_play(self.net)
        return torch.jit.load(io.BytesIO(data), map_location="mps")

    def assert_full_precision_answers(self, sent):
        with torch.no_grad():
            for ours, theirs in zip(sent(self.x), self.net(self.x)):
                self.assertEqual(ours.dtype, torch.float32)
                torch.testing.assert_close(ours, theirs, atol=1e-4, rtol=1e-4)

    def test_input_type_selects_the_precision(self):
        sent = self.sent()
        self.assertTrue(sent.has_half())
        self.assertEqual(norms(sent), 2 * 3, "both copies are folded")
        self.assertEqual(list(sent.parameters()), [], "main tells a folded net by this")
        self.assert_full_precision_answers(sent)
        with torch.no_grad():
            half = sent(self.x.half())
        self.assertEqual({out.dtype for out in half}, {torch.float16})
        expected = client.decoded_outputs(self.net, self.x, half=False)
        value, policy = (out.float() for out in half)
        decoded = torch.cat(
            [value[:, :1].tanh(), value[:, 1:4].softmax(1), value[:, 4:] / 100, policy.softmax(1)], 1
        )
        self.assertLess((decoded - expected).abs().max().item(), client.FOLD_TOLERANCE)

    def test_a_net_that_overflows_in_half_precision_is_sent_without_it(self):
        with torch.no_grad():
            # cancels out in full precision, but is infinite in half precision
            norm = next(m for m in self.net.modules() if m.original_name == "BatchNorm2d")
            norm.weight.mul_(1e6)
            norm.running_var.mul_(1e12)
        sent = self.sent()
        self.assertFalse(hasattr(sent, "has_half"))
        self.assertEqual(norms(sent), 3, "still folded")
        self.assert_full_precision_answers(sent)

    def test_the_trainers_net_stays_in_full_precision(self):
        self.sent()
        self.assertEqual({p.dtype for p in self.net.parameters()}, {torch.float32})

    def test_same_net_gives_the_same_bytes(self):
        first = client.serialise_net_for_play(self.net)
        self.assertEqual(first, client.serialise_net_for_play(self.net))


if __name__ == "__main__":
    unittest.main()
