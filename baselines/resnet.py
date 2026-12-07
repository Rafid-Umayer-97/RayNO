"""Residual convolutional baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn1   = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn2   = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class ResNetRefine(nn.Module):
    """Fully-convolutional residual image-to-image baseline.

    Single-output model; all three stage slots return the same prediction.
    No downsampling, no spectral ops. Residual correction on top of low-fidelity input.
    """

    def __init__(self, in_ch: int = 9, width: int = 128, n_blocks: int = 9):
        super().__init__()
        self.lift = nn.Sequential(
            nn.Conv2d(in_ch, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[_ResBlock(width) for _ in range(n_blocks)])
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, x: torch.Tensor, max_stage: int = 3
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low  = x[:, 0:1]
        pred = low + self.head(self.blocks(self.lift(x)))
        return pred, pred, pred
