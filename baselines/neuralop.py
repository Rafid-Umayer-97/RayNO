"""TFNO, UNO and SFNO baselines built on the neuraloperator library."""

from __future__ import annotations

import torch
import torch.nn as nn


class TFNOBaseline(nn.Module):
    """Thin wrapper around neuralop.models.TFNO.

    Args:
        in_ch:      Number of input channels (default 9).
        hidden:     Hidden / feature width inside the backbone (default 32).
        n_modes:    Fourier modes per spatial dimension (default 16).
        n_layers:   Number of TFNO layers (default 4).
        rank:       Tucker factorization rank, fraction of full rank (default 0.42).
        domain_padding: Fraction of domain to pad for FFT boundary handling (default 0.0625).
    """

    def __init__(
        self,
        in_ch: int = 9,
        hidden: int = 32,
        n_modes: int = 16,
        n_layers: int = 4,
        rank: float = 0.42,
        domain_padding: float = 0.0625,
        **_kwargs,
    ) -> None:
        super().__init__()

        from neuralop.models import TFNO

        self.backbone = TFNO(
            n_modes=(n_modes, n_modes),
            in_channels=in_ch,
            out_channels=hidden,
            hidden_channels=hidden,
            n_layers=n_layers,
            factorization="tucker",
            rank=rank,
            domain_padding=domain_padding,
        )
        self.head_b1 = nn.Conv2d(hidden, 1, kernel_size=1)
        self.head_b2 = nn.Conv2d(hidden, 1, kernel_size=1)
        self.head_b3 = nn.Conv2d(hidden, 1, kernel_size=1)
        for head in (self.head_b1, self.head_b2, self.head_b3):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self, x: torch.Tensor, max_stage: int = 3
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:         (B, 9, H, W) input tensor (float32, contiguous)
            max_stage: accepted for API compatibility; always returns all three outputs.
        Returns:
            (pred_b1, pred_b2, pred_b3)  each (B, 1, H, W)
        """
        low = x[:, 0:1]                     # low-fidelity anchor
        f = self.backbone(x.contiguous())   # (B, hidden, H, W)
        b1 = low + self.head_b1(f)
        b2 = b1 + self.head_b2(f)
        b3 = b2 + self.head_b3(f)
        return b1, b2, b3


class UNOBaseline(nn.Module):
    """Thin wrapper around neuralop.models.UNO.

    Args:
        in_ch:           Number of input channels (default 9).
        hidden:          Base channel width (default 32).
        n_layers:        Number of UNO layers (default 4).
        domain_padding:  Fraction of domain to pad (default 0.0625).
    """

    def __init__(
        self,
        in_ch: int = 9,
        hidden: int = 32,
        n_layers: int = 4,
        domain_padding: float = 0.0625,
        **_kwargs,
    ) -> None:
        super().__init__()

        # Encoder/decoder channel progression
        out_ch = [hidden, hidden * 2, hidden * 2, hidden]
        modes = [(16, 16), (16, 16), (8, 8), (16, 16)]
        scalings = [[1.0, 1.0], [0.5, 0.5], [2.0, 2.0], [1.0, 1.0]]
        # Skip connections: layer 3 receives from layer 0; layer 2 from layer 1
        skips = {3: 0, 2: 1}

        from neuralop.models import UNO

        self.backbone = UNO(
            in_channels=in_ch,
            out_channels=hidden,
            hidden_channels=hidden,
            n_layers=n_layers,
            uno_out_channels=out_ch,
            uno_n_modes=modes,
            uno_scalings=scalings,
            horizontal_skips_map=skips,
            # "soft-gating" skip requires in==out channels; "linear" handles any ratio
            channel_mlp_skip="linear",
            domain_padding=domain_padding,
        )
        self.head_b1 = nn.Conv2d(hidden, 1, kernel_size=1)
        self.head_b2 = nn.Conv2d(hidden, 1, kernel_size=1)
        self.head_b3 = nn.Conv2d(hidden, 1, kernel_size=1)
        for head in (self.head_b1, self.head_b2, self.head_b3):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self, x: torch.Tensor, max_stage: int = 3
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:         (B, 9, H, W) input tensor (float32, contiguous)
            max_stage: accepted for API compatibility; always returns all three outputs.
        Returns:
            (pred_b1, pred_b2, pred_b3)  each (B, 1, H, W)
        """
        low = x[:, 0:1]
        f = self.backbone(x.contiguous())   # (B, hidden, H, W)
        b1 = low + self.head_b1(f)
        b2 = b1 + self.head_b2(f)
        b3 = b2 + self.head_b3(f)
        return b1, b2, b3


class SFNOBaseline(nn.Module):
    """Spherical FNO from neuraloperator, used as a single-output baseline.

    The prediction is a residual on the low-fidelity input channel and is returned
    for all three stage slots.
    """

    def __init__(
        self,
        in_ch: int = 9,
        hidden: int = 132,
        n_modes: tuple[int, int] = (16, 16),
        n_layers: int = 4,
    ):
        super().__init__()
        from neuralop.models import SFNO
        self.net = SFNO(
            n_modes=n_modes,
            in_channels=in_ch,
            out_channels=1,
            hidden_channels=hidden,
            n_layers=n_layers,
            positional_embedding="grid",
        )

    def forward(
        self, x: torch.Tensor, max_stage: int = 3
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low  = x[:, 0:1]
        # SFNO outputs (B, 1, H, W); treat as delta on top of low
        pred = low + self.net(x)
        return pred, pred, pred
