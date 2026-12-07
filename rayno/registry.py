"""Model construction and checkpoint loading."""

from __future__ import annotations

import importlib
from pathlib import Path

import torch
import torch.nn as nn

from .config import (
    BASE_WIDTH, BASELINE_CONFIGS, MODEL_ORDER, RESIDUAL_HEAD_BOTTLENECK, SPECTRAL_IMPL,
    STAGE1_FACTOR_HIDDEN_MODES, STAGE1_FUSE_HIDDEN, STAGE1_WAVELET_BOTTLENECK, STAGE2_FUSE_HIDDEN,
)
from .data import set_norm_stats
from .model import RayNO

# model key -> (module, class name). Baselines are imported only when requested,
# so the optional neuraloperator dependency is not needed for RayNO.
_BASELINES = {
    "cnn": ("baselines.cnn", "PlainCNNBaseline"),
    "unet": ("baselines.unet", "UNetBaseline"),
    "resnet": ("baselines.resnet", "ResNetRefine"),
    "fno": ("baselines.fno", "FNOBaseline"),
    "tfno": ("baselines.neuralop", "TFNOBaseline"),
    "uno": ("baselines.neuralop", "UNOBaseline"),
    "sfno": ("baselines.neuralop", "SFNOBaseline"),
    "wno": ("baselines.wno", "WNOBaseline"),
}


def build_model(model_name: str) -> nn.Module:
    """Build RayNO or one of the baselines with its default configuration."""
    key = model_name.lower()
    if key == "rayno":
        return RayNO(
            base_width=BASE_WIDTH,
            spectral_impl=SPECTRAL_IMPL,
            stage1_factor_hidden_modes=STAGE1_FACTOR_HIDDEN_MODES,
            stage1_wavelet_bottleneck=STAGE1_WAVELET_BOTTLENECK,
            stage1_fuse_hidden=STAGE1_FUSE_HIDDEN,
            stage2_fuse_hidden=STAGE2_FUSE_HIDDEN,
            residual_head_bottleneck=RESIDUAL_HEAD_BOTTLENECK,
        )
    if key not in _BASELINES:
        raise ValueError(f"Unknown model '{model_name}'. Available: {', '.join(MODEL_ORDER)}")
    module_name, class_name = _BASELINES[key]
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except ModuleNotFoundError as exc:
        raise ImportError(f"Model '{key}' needs an optional package: {exc.name}") from exc
    kwargs = dict(BASELINE_CONFIGS[key].kwargs)
    return cls(**kwargs)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(checkpoint_path: str | Path, device: torch.device | str = "cpu", model_name: str | None = None):
    """Load a checkpoint written by ``train.py`` (or the released RayNO weights).

    Sets the dB normalisation statistics stored in the checkpoint, builds the model
    and loads the weights strictly. Returns ``(model, checkpoint_dict)``.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    name = (model_name or checkpoint.get("model", "rayno")).lower()
    stats = checkpoint.get("stats", checkpoint)
    if "mu_train" not in stats or "sigma_train" not in stats:
        raise KeyError(f"{checkpoint_path} does not contain normalisation statistics (mu_train, sigma_train).")
    set_norm_stats(stats["mu_train"], stats["sigma_train"])
    model = build_model(name).to(device)
    state = checkpoint.get("model_state_dict", checkpoint)
    state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, checkpoint
