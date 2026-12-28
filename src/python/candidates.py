"""Candidate networks for comparenets.py. Nothing in the live run uses them.

Each takes the 21x8x8 input and returns (value (b, 5), policy (b, 1880)), like network.TrueNet.
"""

from torch import nn

import network


class FromToPolicyHead(nn.Module):
    def __init__(self, channels: int, query_channels: int):
        super().__init__()
        raise NotImplementedError


class ResNetFromTo(network.TrueNet):
    def __init__(self, num_resBlocks=16, num_hidden=128, query_channels=128):
        super().__init__()
        raise NotImplementedError


class Chessformer(nn.Module):
    def __init__(self, d_model=256, depth=8, heads=8, d_ff=256):
        super().__init__()
        raise NotImplementedError
