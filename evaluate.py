"""Evaluate a trained checkpoint on the test split.

Writes overall metrics (metrics.json) and per-map RMSE/MAE (per_map_metrics.csv).

Example:
    python evaluate.py --checkpoint runs/rayno/best.pt --data-root data/indoor --out-dir results/rayno
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from rayno.config import BASELINE_CONFIGS, BATCH_SIZE, FLOOR_DB
from rayno.data import BaselineDataset, RayNODataset, build_runtime_constants, load_data_splits, load_shards_to_numpy, set_norm_stats
from rayno.features import precompute_rayno_features
from rayno.metrics import build_wireless_reference, compute_full_metrics
from rayno.registry import load_checkpoint
from train import predict_db


@torch.no_grad()
def run_inference(model, dataset, model_name: str, batch_size: int, device: torch.device):
    preds, refs, masks = [], [], []
    for batch in dataset.get_batches(batch_size=batch_size, shuffle=False):
        pred_db = predict_db(model, batch, model_name, device)
        ref_db = batch["b3_u"]
        mask = torch.isfinite(ref_db) & (ref_db > FLOOR_DB + 1e-3)
        preds.append(torch.nan_to_num(pred_db, nan=FLOOR_DB).cpu().numpy().squeeze(1))
        refs.append(torch.where(torch.isfinite(ref_db), ref_db, torch.full_like(ref_db, FLOOR_DB)).cpu().numpy().squeeze(1))
        masks.append(mask.cpu().numpy().squeeze(1))
    return np.concatenate(preds), np.concatenate(refs), np.concatenate(masks)


def per_map_errors(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> list[dict]:
    rows = []
    for i in range(pred.shape[0]):
        diff = np.where(mask[i], pred[i] - ref[i], 0.0)
        n = max(int(mask[i].sum()), 1)
        rows.append({"index": i, "RMSE(dB)": float(np.sqrt((diff ** 2).sum() / n)), "MAE(dB)": float(np.abs(diff).sum() / n)})
    return rows


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    model_name = ckpt.get("model", "rayno")
    batch_size = args.batch_size or (BATCH_SIZE if model_name == "rayno" else BASELINE_CONFIGS[model_name].batch_size)

    if model_name == "rayno":
        test_np = load_shards_to_numpy(Path(args.data_root), split="test", has_ultra=True, max_shards=args.max_test_shards)
        dataset = RayNODataset(test_np, device=device, has_ultra=True)
        precompute_rayno_features(dataset, device=device, with_targets=False)
    else:
        constants = ckpt.get("runtime_constants")
        if constants is None:
            train_np, _, test_np, stats = load_data_splits(Path(args.data_root), max_test_shards=args.max_test_shards)
            constants = build_runtime_constants(train_np, test_np, stats)
            set_norm_stats(ckpt["stats"]["mu_train"], ckpt["stats"]["sigma_train"])
        else:
            test_np = load_shards_to_numpy(Path(args.data_root), split="test", has_ultra=True, max_shards=args.max_test_shards)
        dataset = BaselineDataset(test_np, constants, device=device, has_ultra=True)

    pred, ref, mask = run_inference(model, dataset, model_name, batch_size, device)
    wireless_ref = build_wireless_reference(ref, mask, device)
    metrics = compute_full_metrics(pred, ref, mask, device=device, batch_size=batch_size, wireless_ref=wireless_ref)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps({"model": model_name, **metrics}, indent=2) + "\n", encoding="utf-8")
    rows = per_map_errors(pred, ref, mask)
    with (out_dir / "per_map_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if args.save_predictions:
        np.save(out_dir / "predictions_db.npy", pred.astype(np.float32))
    print(f"model={model_name}  maps={len(rows)}  RMSE={metrics['RMSE(dB)']:.3f} dB  MAE={metrics['MAE(dB)']:.3f} dB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a RayNO or baseline checkpoint against the high-fidelity reference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-test-shards", type=int, default=None)
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
