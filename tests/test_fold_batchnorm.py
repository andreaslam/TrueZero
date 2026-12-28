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


if __name__ == "__main__":
    unittest.main()
