"""candidates.py: the from-to policy head, the ResNet that uses it, and the Chessformer.

Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import io
import os
import re
import unittest

import torch

import candidates
import network

MVS_RS = os.path.join(os.path.dirname(__file__), "..", "src", "rust", "mvs.rs")


def move_list():
    """The 1880 moves in policy order, read from the Rust engine's own table."""
    with open(MVS_RS) as f:
        moves = re.findall(r'"([a-h][1-8][a-h][1-8][qrbn]?)"', f.read())
    assert len(moves) == 1880
    return moves


def square(name):
    return "abcdefgh".index(name[0]), int(name[1]) - 1  # file, rank


def small_nets():
    return {
        "resnet from-to": candidates.ResNetFromTo(
            num_resBlocks=1, num_hidden=16, query_channels=8
        ),
        "chessformer": candidates.Chessformer(d_model=32, depth=2, heads=4, d_ff=32),
    }


class FromToPolicyHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.head = candidates.FromToPolicyHead(channels=16, query_channels=8)
        self.moves = move_list()

    def test_every_move_reads_exactly_its_own_two_squares(self):
        # 78 of 88 promotions fail this in lib's AttentionPolicyHead
        x = torch.randn(1, 16, 8, 8)
        with torch.no_grad():
            before = self.head(x)[0]
            changed = [set() for _ in self.moves]
            for file in range(8):
                for rank in range(8):
                    y = x.clone()
                    y[0, :, rank, file] += 1.0
                    moved = (self.head(y)[0] - before).abs() > 1e-6
                    for i in moved.nonzero().flatten().tolist():
                        changed[i].add((file, rank))
        for move, squares in zip(self.moves, changed):
            self.assertEqual(squares, {square(move[:2]), square(move[2:4])}, move)

    def test_no_two_moves_share_a_logit(self):
        with torch.no_grad():
            logits = self.head(torch.randn(1, 16, 8, 8).double().float())[0]
        # lib's head gives a7b8q and a7a8n the same logit in every position
        self.assertEqual(len(set(logits.tolist())), 1880)

    def test_it_can_learn_each_promotion_separately(self):
        by_name = {m: i for i, m in enumerate(self.moves)}
        x = torch.randn(1, 16, 8, 8)
        for name in ("a7b8q", "a7a8n", "h7h8n", "h7h8r"):
            head = candidates.FromToPolicyHead(channels=16, query_channels=8)
            op = torch.optim.Adam(head.parameters(), lr=1e-2)
            target = torch.tensor([by_name[name]])
            for _ in range(200):
                loss = torch.nn.functional.cross_entropy(head(x), target)
                op.zero_grad()
                loss.backward()
                op.step()
            self.assertLess(loss.item(), 0.01, name)


class NetTests(unittest.TestCase):
    def test_interface_and_torchscript_round_trip(self):
        for name, net in small_nets().items():
            net.eval()
            buffer = io.BytesIO()
            torch.jit.save(torch.jit.script(net), buffer)
            buffer.seek(0)
            loaded = torch.jit.load(buffer)
            for batch in (1, 3):
                x = torch.rand(batch, 21, 8, 8)
                with torch.no_grad():
                    value, policy = net(x)
                    value2, policy2 = loaded(x)
                self.assertEqual(value.shape, (batch, 5), name)
                self.assertEqual(policy.shape, (batch, 1880), name)
                self.assertTrue(torch.allclose(value, value2, atol=1e-5), name)
                self.assertTrue(torch.allclose(policy, policy2, atol=1e-5), name)

    def test_every_parameter_gets_a_gradient(self):
        for name, net in small_nets().items():
            value, policy = net(torch.rand(4, 21, 8, 8))
            (value.square().sum() + policy.square().sum()).backward()
            for key, p in net.named_parameters():
                self.assertIsNotNone(p.grad, f"{name} {key}")
                self.assertGreater(p.grad.abs().sum().item(), 0.0, f"{name} {key}")

    def test_the_halfmove_clock_is_scaled_like_run_2(self):
        # raw clock values reach 100; every net must divide them, as network.scale_input does
        for name, net in small_nets().items():
            net.eval()
            seen = []
            first = net.startBlock if name.startswith("resnet") else net.embed
            first.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
            x = torch.zeros(1, 21, 8, 8)
            x[:, network.HALFMOVE_CLOCK_CHANNEL] = 100.0
            with torch.no_grad():
                net(x)
            self.assertAlmostEqual(seen[0].max().item(), 1.0, msg=name)

    def test_the_resnet_differs_from_run_2_only_in_the_policy_head(self):
        def shapes(net):
            return {
                k: tuple(v.shape)
                for k, v in net.state_dict().items()
                if not k.startswith("policyHead") and k != "flat_to_conv"
            }

        self.assertEqual(shapes(candidates.ResNetFromTo()), shapes(network.TrueNet()))

    def test_the_chessformer_bias_depends_on_the_board(self):
        # smolgen, unlike a fixed relative encoding, gives each position its own biases
        net = candidates.Chessformer(d_model=32, depth=2, heads=4, d_ff=32)
        bias = net.encoders[0].bias
        with torch.no_grad():
            out = bias(torch.randn(2, 64, 32), net.templates)
        self.assertEqual(out.shape, (2, 4, 64, 64))
        self.assertGreater((out[0] - out[1]).abs().max().item(), 1e-6)

    def test_default_sizes(self):
        def millions(net):
            return sum(p.numel() for p in net.parameters()) / 1e6

        self.assertAlmostEqual(millions(candidates.ResNetFromTo()), 4.9, delta=0.2)
        # GAB-4M in arXiv 2605.19091, table 5: 8 layers, 256 wide, heads of 32, 4.01M
        self.assertAlmostEqual(millions(candidates.Chessformer()), 4.0, delta=0.3)


if __name__ == "__main__":
    unittest.main()
