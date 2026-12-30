"""SVTR visual attention and neighbour guidance, using exportable tensor operations."""

from math import sqrt

from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.depth = width // heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, width * 2)
        self.out = nn.Linear(width, width)

    def forward(self, query, memory, mask=None):
        def split(x):
            return x.reshape(x.shape[0], -1, self.heads, self.depth).transpose(1, 2)

        q = split(self.query(query))
        k, v = map(split, self.key_value(memory).chunk(2, dim=-1))
        logits = q @ k.transpose(-2, -1) / sqrt(self.depth)
        if mask is not None:
            logits = logits + mask
        context = logits.softmax(-1) @ v
        return self.out(context.transpose(1, 2).reshape_as(query))


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )

    def forward(self, x, mask=None):
        q = self.norm(x)
        x = x + self.attention(q, q, mask)
        return x + self.ff(x)
