"""Plain convolutional baseline."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.conv(x))))


class ConvStage(nn.Module):
    def __init__(self, ch: int, n_layers: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(*[ConvBNAct(ch, ch, kernel_size=3, dropout=dropout) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlainCNNBaseline(nn.Module):
    """
    Traditional fully-convolutional baseline.

    Input:
        x: (B, 9, H, W) shared baseline input; channel 0 is the normalised
        low-fidelity map.

    Output:
        stage-wise cumulative predictions (b1, b2, b3)
    """

    def __init__(self, in_ch: int = 9, width: int = 96, stem_layers: int = 2, stage_layers: int = 3, dropout: float = 0.0):
        super().__init__()
        stem = []
        for i in range(stem_layers):
            stem.append(ConvBNAct(in_ch if i == 0 else width, width, kernel_size=3, dropout=dropout))
        self.stem = nn.Sequential(*stem)
        self.stage1 = ConvStage(width, stage_layers, dropout=dropout)
        self.stage2 = ConvStage(width, stage_layers, dropout=dropout)
        self.stage3 = ConvStage(width, stage_layers, dropout=dropout)
        self.head_b1 = nn.Conv2d(width, 1, kernel_size=1)
        self.head_b2 = nn.Conv2d(width, 1, kernel_size=1)
        self.head_b3 = nn.Conv2d(width, 1, kernel_size=1)

        nn.init.zeros_(self.head_b1.weight)
        nn.init.zeros_(self.head_b1.bias)
        nn.init.zeros_(self.head_b2.weight)
        nn.init.zeros_(self.head_b2.bias)
        nn.init.zeros_(self.head_b3.weight)
        nn.init.zeros_(self.head_b3.bias)

    def forward(self, x: torch.Tensor, max_stage: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low = x[:, 0:1]
        f0 = self.stem(x)
        f1 = self.stage1(f0)
        out_b1 = low + self.head_b1(f1)
        if max_stage == 1:
            return out_b1, out_b1, out_b1

        f2 = self.stage2(f1)
        out_b2 = out_b1 + self.head_b2(f2)
        if max_stage == 2:
            return out_b1, out_b2, out_b2

        f3 = self.stage3(f2)
        out_b3 = out_b2 + self.head_b3(f3)
        return out_b1, out_b2, out_b3
