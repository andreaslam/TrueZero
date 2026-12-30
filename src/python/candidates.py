"""Candidate networks for comparenets.py. The live run uses one only after switchhead.py.

Each takes the 21x8x8 input and returns (value (b, 5), policy (b, 1880)), like network.TrueNet.
"""

import torch
import torch.nn.functional as F
from torch import nn

import network
from lib.mapping.mapping import CHESS_FLAT_TO_MOVE_INPUT

SQUARES = 64
PROMOTION_PIECES = 4
TARGETS = SQUARES + PROMOTION_PIECES * 8  # 64 squares, then (piece, file) on rank 8


def from_to_indices() -> torch.Tensor:
    """For each of the 1880 moves, its place in the flattened (from, target) score table."""
    indices = []
    for row in CHESS_FLAT_TO_MOVE_INPUT:
        # columns: from, to, _, queen, rook, bishop, knight, no promotion
        start, target = int(row[0]), int(row[1])
        kind = [int(v) for v in row[3:8]].index(1)
        if kind < PROMOTION_PIECES:
            target = SQUARES + kind * 8 + target % 8
        indices.append(start * TARGETS + target)
    return torch.tensor(indices, dtype=torch.int64)


class FromToPolicyHead(nn.Module):
    """Scores a move by the dot product of its from-square and its to-square.

    The idea of KZero's AttentionPolicyHead, with the promotion moves laid out so that each one
    reads its own target square. In lib's head, 78 of the 88 promotions read another square and
    15 pairs of moves share a score.
    """

    def __init__(self, channels: int, query_channels: int):
        super().__init__()
        self.query_channels = query_channels
        self.scale = query_channels**-0.5
        self.from_to = nn.Conv2d(channels, 2 * query_channels, kernel_size=1)
        self.promotion = nn.Conv2d(
            channels, PROMOTION_PIECES * query_channels, kernel_size=1
        )
        self.register_buffer("from_to_index", from_to_indices())

    def forward(self, x):
        q = self.query_channels
        squares = self.from_to(x).flatten(2)  # (b, 2q, 64)
        # rank 8 for the side to move: (b, pieces * q, 1, 8) -> (b, q, pieces * 8)
        promotion = self.promotion(x[:, :, 7:8, :])
        promotion = promotion.view(x.shape[0], -1, q, 8).permute(0, 2, 1, 3).flatten(2)

        targets = torch.cat([squares[:, q:], promotion], dim=2)
        scores = torch.bmm(squares[:, :q].transpose(1, 2), targets) * self.scale
        return scores.flatten(1).index_select(1, self.from_to_index)


class ResNetFromTo(network.TrueNet):
    """The run 2 network with only its policy head replaced."""

    def __init__(self, num_resBlocks=16, num_hidden=128, query_channels=128):
        super().__init__(num_resBlocks=num_resBlocks, num_hidden=num_hidden)
        del self.flat_to_conv
        self.policyHead = FromToPolicyHead(num_hidden, query_channels)

    def forward(self, x):
        x = self.startBlock(network.scale_input(x))
        for block in self.backBone:
            x = block(x)
        x = self.backBoneNorm(x)
        return self.valueHead(x), self.policyHead(x)


def with_from_to_head(old):
    """A ResNetFromTo with the weights of `old`, a TrueNet's state_dict, and a new policy head."""
    if "policyHead.from_to.weight" in old:
        raise SystemExit("[Error] this net already has the from-to head.")
    hidden = old["backBoneNorm.weight"].shape[0]
    blocks = sum(key.endswith(".conv1.weight") for key in old)
    net = ResNetFromTo(blocks, hidden)
    kept = {
        key: value
        for key, value in old.items()
        if not key.startswith("policyHead.") and key != "flat_to_conv"
    }
    head = {f"policyHead.{k}": v for k, v in net.policyHead.state_dict().items()}
    net.load_state_dict({**kept, **head})
    return net


class GeometricAttentionBias(nn.Module):
    """Lc0's "smolgen" (arXiv 2605.19091, section 3.2).

    Compresses the whole board, then mixes the shared 64x64 templates into one attention bias
    per head, so the squares a head looks at can change with the position.
    """

    def __init__(self, d_model: int, heads: int, d1: int, d2: int, d3: int):
        super().__init__()
        self.heads = heads
        self.d3 = d3
        self.compress = nn.Linear(d_model, d1)
        self.dense1 = nn.Linear(SQUARES * d1, d2)
        self.norm1 = nn.LayerNorm(d2)
        self.dense2 = nn.Linear(d2, heads * d3)
        self.norm2 = nn.LayerNorm(heads * d3)

    def forward(self, x, templates):
        y = self.compress(x).flatten(1)
        y = self.norm1(F.gelu(self.dense1(y)))
        y = self.norm2(F.gelu(self.dense2(y)))
        bias = torch.matmul(y.view(-1, self.heads, self.d3), templates)
        return bias.view(-1, self.heads, 64, 64)


class EncoderLayer(nn.Module):
    """Post-norm encoder layer with DeepNorm scaling (arXiv 2203.00555), as in Chessformer."""

    def __init__(self, d_model: int, depth: int, heads: int, d_ff: int):
        super().__init__()
        assert d_model % heads == 0
        self.heads = heads
        self.bias = GeometricAttentionBias(d_model, heads, d1=8, d2=32, d3=32)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.norm_att = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)

        self.alpha = (2.0 * depth) ** 0.25
        beta = (8.0 * depth) ** -0.25
        for layer in (self.query, self.key):
            nn.init.xavier_normal_(layer.weight)
        for layer in (self.value, self.out, self.ff1, self.ff2):
            nn.init.xavier_normal_(layer.weight, gain=beta)
        for layer in (self.out, self.ff1, self.ff2):
            nn.init.zeros_(layer.bias)

    def split_heads(self, x):
        return x.view(x.shape[0], 64, self.heads, -1).transpose(1, 2)

    def forward(self, x, templates):
        query = self.split_heads(self.query(x))
        attention = F.scaled_dot_product_attention(
            query,
            self.split_heads(self.key(x)),
            self.split_heads(self.value(x)),
            # autocast does not convert the mask, and its type must match the query's
            attn_mask=self.bias(x, templates).to(query.dtype),
        )
        attention = self.out(attention.transpose(1, 2).flatten(2))
        x = self.norm_att(x * self.alpha + attention)
        return self.norm_ff(x * self.alpha + self.ff2(F.mish(self.ff1(x))))


class Chessformer(nn.Module):
    """A small Chessformer: the 64 squares are the tokens of a transformer encoder.

    The defaults are the 4M-parameter net of arXiv 2605.19091, table 5.
    """

    def __init__(self, d_model=256, depth=8, heads=8, d_ff=256):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Linear(21, d_model)
        self.square_scale = nn.Parameter(torch.ones(SQUARES, d_model))
        self.square_offset = nn.Parameter(torch.zeros(SQUARES, d_model))
        # attention bias templates, shared by every layer
        self.templates = nn.Parameter(torch.randn(32, SQUARES * SQUARES) * 32**-0.5)
        self.encoders = nn.ModuleList(
            [EncoderLayer(d_model, depth, heads, d_ff) for _ in range(depth)]
        )
        self.valueHead = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.Mish(),
            nn.Flatten(),
            nn.Linear(SQUARES * 32, 128),
            nn.Mish(),
            nn.Linear(128, 5),
        )
        self.policyHead = FromToPolicyHead(d_model, d_model)

    def forward(self, x):
        x = self.embed(network.scale_input(x).flatten(2).transpose(1, 2))
        x = x * self.square_scale + self.square_offset
        for encoder in self.encoders:
            x = encoder(x, self.templates)
        board = x.transpose(1, 2).reshape(-1, self.d_model, 8, 8)
        return self.valueHead(x), self.policyHead(board)
