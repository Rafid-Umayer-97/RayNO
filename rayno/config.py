"""Default hyperparameters for RayNO and the baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FLOOR_DB = -150.0
DB_MAX = 20.0
DATA_RANGE_DB = DB_MAX - FLOOR_DB
EPS = 1e-6

NUM_MATERIALS = 4
MAT_EMBED_DIM = 8

BASE_WIDTH = 128
TRANSPORT_WIDTH = 24
SPECTRAL_IMPL = "factorized"
STAGE1_FACTOR_HIDDEN_MODES = 64
STAGE1_WAVELET_BOTTLENECK = 192
STAGE1_FUSE_HIDDEN = 96
STAGE2_FUSE_HIDDEN = 96
RESIDUAL_HEAD_BOTTLENECK = 64
DIFF_INNER_WIDTH = 32
DIFF_NUM_DIRS = 8
GRAPH_TOPK = 192
GRAPH_WIDTH = 32

GEOM_HARD_CH = 17
SEM_HARD_CH = 5
SEM_CTX_WIDTH = BASE_WIDTH
RAY_FEAT_CH = 5

BATCH_SIZE = 32
EPOCHS = 35
STAGE1_END = 6
STAGE2_END = 12
TRANSPORT_START_EPOCH = 20
TRANSPORT_RAMP_EPOCHS = 14
POLISH_START_EPOCH = 52

BASE_LR = 8e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0

LOSS_WEIGHTS = {
    "b1": 0.55,
    "b2": 1.00,
    "b3": 1.60,
    "sob": 0.15,
    "ray1": 0.20,
    "ray2": 0.28,
    "ray3": 0.40,
}

INPUT_CHANNELS = 9
SDF_CLIP = 3.0

OUTAGE_THRESHOLD_DBM = -105.0
LOCAL_STD_WINDOW = 9
HIGHVAR_Q = 0.85
CELL_EDGE_Q = 0.20
BW_HZ = 20e6
NOISE_FIGURE_DB = 7.0

OPTIONAL_MODELS = {"tfno", "uno", "sfno"}
MODEL_ORDER = [
    "rayno",
    "cnn",
    "unet",
    "resnet",
    "fno",
    "tfno",
    "uno",
    "sfno",
    "wno",
]

@dataclass(frozen=True)
class ModelConfig:
    key: str
    kwargs: dict[str, Any]
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float = WEIGHT_DECAY
    grad_clip_norm: float = GRAD_CLIP_NORM
    polish_start_epoch: int = 30

BASELINE_CONFIGS: dict[str, ModelConfig] = {
    "cnn": ModelConfig("cnn", {"in_ch": INPUT_CHANNELS, "width": 168, "stem_layers": 2, "stage_layers": 3, "dropout": 0.0}, 64, 80, 8e-4, polish_start_epoch=60),
    "fno": ModelConfig("fno", {"in_ch": INPUT_CHANNELS, "width": 28, "modes_x": 13, "modes_y": 13, "stem_mlp_ratio": 2, "stage_blocks": 3, "dropout": 0.0}, 64, 40, 8e-4),
    "unet": ModelConfig("unet", {"in_ch": INPUT_CHANNELS, "base_ch": 36, "dropout": 0.0}, 32, 40, 8e-4),
    "tfno": ModelConfig("tfno", {"in_ch": INPUT_CHANNELS, "hidden": 100, "n_modes": 16, "n_layers": 4, "rank": 0.42, "domain_padding": 0.0625}, 32, 40, 8e-4),
    "uno": ModelConfig("uno", {"in_ch": INPUT_CHANNELS, "hidden": 45, "n_layers": 4, "domain_padding": 0.0625}, 32, 40, 8e-4),
    "resnet": ModelConfig("resnet", {"in_ch": INPUT_CHANNELS, "width": 128, "n_blocks": 9}, 64, 40, 8e-4),
    "sfno": ModelConfig("sfno", {"in_ch": INPUT_CHANNELS, "hidden": 132, "n_modes": (16, 16), "n_layers": 4}, 32, 40, 8e-4),
    "wno": ModelConfig("wno", {"in_ch": INPUT_CHANNELS, "width": 96, "n_blocks": 11}, 32, 40, 8e-4),
}
