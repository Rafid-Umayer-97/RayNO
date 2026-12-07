"""Quick checks that every model builds and runs, and that the released weights load."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rayno import RayNODataset, build_model, count_trainable_parameters, load_checkpoint, precompute_rayno_features, rayno_forward
from rayno.config import MODEL_ORDER, OPTIONAL_MODELS
from rayno.data import load_shards_to_numpy

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "rayno_indoor.pt"
SAMPLE = ROOT / "data" / "sample"


def write_synthetic_dataset(root: Path, n: int = 2, size: int = 128) -> None:
    rng = np.random.default_rng(0)
    for split, prefix, ultra in [("train", "train", False), ("val", "test", True), ("test", "test", True)]:
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        base = rng.normal(-80.0, 8.0, size=(n, size, size)).astype(np.float32)
        payload = {
            "low_db": base + rng.normal(0.0, 3.0, size=base.shape).astype(np.float32),
            "b1_db": base + 1.0,
            "b2_db": base + 0.5,
            "b3_db": base,
            "sdf_map": rng.normal(0.0, 1.0, size=base.shape).astype(np.float32),
            "dist_map_3d": rng.uniform(0.5, 12.0, size=base.shape).astype(np.float32),
            "plane_center": np.tile(np.array([[0.0, 0.0, 1.5]], dtype=np.float32), (n, 1)),
        }
        if ultra:
            payload["b3_ultra_db"] = base + rng.normal(0.0, 1.0, size=base.shape).astype(np.float32)
        np.savez(d / f"{prefix}_shard_000.npz", **payload)
        np.savez(d / f"{prefix}_shard_000_materials.npz", material_map=rng.integers(0, 4, size=base.shape))


@pytest.mark.parametrize("name", [m for m in MODEL_ORDER if m != "rayno"])
def test_baseline_forward(name):
    try:
        model = build_model(name).eval()
    except ImportError as exc:
        if name in OPTIONAL_MODELS:
            pytest.skip(str(exc))
        raise
    with torch.no_grad():
        _, _, out = model(torch.randn(1, 9, 128, 128), max_stage=3)
    assert out.shape == (1, 1, 128, 128)
    assert torch.isfinite(out).all()


def test_rayno_parameter_count():
    n = count_trainable_parameters(build_model("rayno"))
    assert 2.4e6 < n < 2.6e6


def test_released_weights_on_sample():
    model, _ = load_checkpoint(CHECKPOINT)
    raw = load_shards_to_numpy(SAMPLE, split="test", has_ultra=True, max_shards=1)
    dataset = RayNODataset({k: v[:2] for k, v in raw.items()}, device=torch.device("cpu"), has_ultra=True)
    precompute_rayno_features(dataset, device=torch.device("cpu"), with_targets=False)
    batch = next(dataset.get_batches(batch_size=2, shuffle=False))
    with torch.no_grad():
        outs = rayno_forward(model, batch, torch.device("cpu"))
    assert all(o.shape == (2, 1, 128, 128) and torch.isfinite(o).all() for o in outs)


@pytest.mark.parametrize("name", ["cnn", "rayno"])
def test_train_and_evaluate_scripts(tmp_path, name):
    data = tmp_path / "data"
    write_synthetic_dataset(data)
    run = tmp_path / "run"
    subprocess.run([sys.executable, "train.py", "--model", name, "--data-root", str(data), "--out-dir", str(run),
                    "--epochs", "1", "--batch-size", "2"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "evaluate.py", "--checkpoint", str(run / "best.pt"), "--data-root", str(data),
                    "--out-dir", str(tmp_path / "eval"), "--batch-size", "2"], cwd=ROOT, check=True)
    assert (tmp_path / "eval" / "metrics.json").exists()
