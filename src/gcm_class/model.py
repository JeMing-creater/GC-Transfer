"""Masked axial context and hierarchical RankMIL on frozen patch features."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import VIEWS

CHANNELS, TOP_K = 64, 8


class AxialContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.positions = nn.Parameter(torch.zeros(1, VIEWS, CHANNELS))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, CHANNELS))
        self.layers = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(CHANNELS), nn.Linear(CHANNELS, CHANNELS), nn.GELU())
            for _ in range(2)
        )
        self.convolutions = nn.ModuleList(
            nn.Conv1d(CHANNELS, CHANNELS, 3, padding=d, dilation=d, groups=CHANNELS)
            for d in (1, 2)
        )
        self.projections = nn.ModuleList(nn.Linear(CHANNELS, CHANNELS) for _ in range(2))

    def forward(self, tokens, mask=None):
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        x = tokens + self.positions
        for layer, conv, projection in zip(self.layers, self.convolutions, self.projections):
            x = x + .25 * projection(conv(layer(x).transpose(1, 2)).transpose(1, 2))
        return x


class RankMIL(nn.Module):
    """Produce a patient logit from [batch, modality, 15, 49, channel] features."""

    def __init__(self, raw_channels, modalities, *, axial=False):
        super().__init__()
        self.adapter = nn.Linear(raw_channels, CHANNELS, bias=False)
        nn.init.zeros_(self.adapter.weight)
        self.spatial_v = nn.Linear(CHANNELS, 8)
        self.spatial_u = nn.Linear(CHANNELS, 8)
        self.spatial_w = nn.Linear(8, 1, bias=False)
        self.slice_v = nn.Linear(CHANNELS, 8)
        self.slice_u = nn.Linear(CHANNELS, 8)
        self.slice_w = nn.Linear(8, 1, bias=False)
        # Keep the original two-row initialization in the T2-only head as well.
        rows = 2 if axial else modalities
        self.mean = nn.Parameter(torch.randn(rows, CHANNELS) * .025)
        self.spread = nn.Parameter(torch.zeros(rows, CHANNELS))
        self.bias = nn.Parameter(torch.zeros(()))
        self.context = AxialContext() if axial else None
        if axial:
            self.context_weight = nn.Parameter(torch.zeros(()))

    def forward(self, raw, projected, scale):
        with torch.autocast(raw.device.type, dtype=torch.bfloat16, enabled=raw.is_cuda):
            delta = self.adapter(raw)
        grid = projected + delta.float() / scale[None, :, None, None]
        spatial = self.spatial_w(
            self.spatial_v(grid).tanh() * self.spatial_u(grid).sigmoid()
        ).squeeze(-1).softmax(dim=-1)
        views = (grid * spatial.unsqueeze(-1)).sum(dim=3)
        if self.context is not None:
            average = grid.mean(dim=3)[:, 0]
            views = views + self.context_weight.tanh() * (self.context(average) - average)[:, None]
        attention = self.slice_w(
            self.slice_v(views).tanh() * self.slice_u(views).sigmoid()
        ).squeeze(-1).softmax(dim=-1)
        weights, indices = attention.topk(TOP_K, dim=-1)
        selected = views.gather(2, indices.unsqueeze(-1).expand(-1, -1, -1, CHANNELS))
        # Keep the original attention mass after selection as in the experiment.
        pooled = (selected * weights.unsqueeze(-1)).sum(dim=2)
        spread = grid.flatten(2, 3).std(dim=2, unbiased=False)
        mean_weight = self.mean[1:] if self.context is not None else self.mean
        spread_weight = self.spread[1:] if self.context is not None else self.spread
        return ((pooled * mean_weight) + (spread - 1) * spread_weight).sum(-1).mean(-1) + self.bias


def ranking_loss(logits, labels, positive_weight):
    bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight)
    positive, negative = logits[labels == 1], logits[labels == 0]
    if not len(positive) or not len(negative):
        return bce
    margins = F.softplus(negative[None, :] - positive[:, None])
    hard = negative.topk(max(1, math.ceil(.2 * len(negative)))).indices
    return .5 * bce + .5 * (.75 * margins.mean() + .25 * margins[:, hard].mean())
