"""DLinear (channel-independent parameters, `individual=True`) wrapped with the per-window
instance normalization used by TAFAS / COSA (`models/forecast.py`, NST branch):
  means/stdev computed on the input window and detached, prediction de-normalized with them.
The same frozen checkpoint is shared by every method of the same (dataset, seed).
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.k = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):  # (B, L, C)
        front = x[:, :1, :].repeat(1, (self.k - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.k - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    def __init__(self, L: int, H: int, C: int, kernel_size: int = 25):
        super().__init__()
        self.L, self.H, self.C = L, H, C
        self.decomp = MovingAvg(kernel_size)
        self.seasonal = nn.ModuleList([nn.Linear(L, H) for _ in range(C)])
        self.trend = nn.ModuleList([nn.Linear(L, H) for _ in range(C)])

    def forward(self, x):  # (B, L, C) -> (B, H, C)
        trend = self.decomp(x)
        seas = x - trend
        outs = [self.seasonal[c](seas[:, :, c]) + self.trend[c](trend[:, :, c]) for c in range(self.C)]
        return torch.stack(outs, dim=-1)


class Backbone(nn.Module):
    """x (B, L, C) on the train-standardized scale -> y (B, H, C) on the same scale."""

    def __init__(self, L: int, H: int, C: int):
        super().__init__()
        self.net = DLinear(L, H, C)

    def forward(self, x):
        means = x.mean(1, keepdim=True).detach()
        xc = x - means
        stdev = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        y = self.net(xc / stdev)
        return y * stdev + means


def freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def state_hash(model: nn.Module) -> str:
    """Hash of every parameter AND buffer (used by the frozen-backbone test)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def n_params(model: nn.Module, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))
