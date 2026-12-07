"""Train RayNO or a baseline on processed radio-map shards.

Example:
    python train.py --model rayno --data-root data/indoor --out-dir runs/rayno
    python train.py --model unet  --data-root data/indoor --out-dir runs/unet
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rayno.config import (
    BASE_LR, BASELINE_CONFIGS, BATCH_SIZE, DB_MAX, EPOCHS, FLOOR_DB, GRAD_CLIP_NORM, LOSS_WEIGHTS,
    MODEL_ORDER, POLISH_START_EPOCH, STAGE1_END, STAGE2_END, TRANSPORT_RAMP_EPOCHS,
    TRANSPORT_START_EPOCH, WEIGHT_DECAY,
)
from rayno.data import BaselineDataset, RayNODataset, build_runtime_constants, denorm_db, load_data_splits, set_norm_stats
from rayno.features import make_ray_bank, precompute_rayno_features, rayno_forward
from rayno.losses import (
    confidence_modulated_geometry_weight,
    distance_modulated_sobolev,
    masked_huber,
    modulated_huber,
    weighted_masked_feature_huber,
)
from rayno.metrics import compute_cv_metrics
from rayno.registry import build_model, count_trainable_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_device() -> torch.device:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return dev


def _split_decay(named_params):
    decay, no_decay = [], []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


def make_optimizer(model: nn.Module, lr: float, weight_decay: float):
    """AdamW without weight decay on biases and normalisation parameters."""
    decay, no_decay = _split_decay(model.named_parameters())
    return torch.optim.AdamW([
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), eps=1e-8)


def lr_multiplier(epoch: int, warmup: int = 3, polish_start: int = POLISH_START_EPOCH, polish_mult: float = 0.12) -> float:
    """Linear warm-up, cosine decay to 0.2, then a constant low rate."""
    if epoch < warmup:
        return float(epoch + 1) / float(warmup)
    if epoch < polish_start:
        t = (epoch - warmup) / max(polish_start - warmup, 1)
        return 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * t))
    return polish_mult


def stage_schedule(epoch: int) -> tuple[int, bool, float]:
    """Stage curriculum: (deepest active stage, transport loss on, transport weight)."""
    if epoch < STAGE1_END:
        return 1, False, 0.0
    if epoch < STAGE2_END:
        return 2, False, 0.0
    if epoch < TRANSPORT_START_EPOCH:
        return 3, False, 0.0
    return 3, True, min(1.0, (epoch - TRANSPORT_START_EPOCH + 1) / max(TRANSPORT_RAMP_EPOCHS, 1))


def rayno_loss(model: nn.Module, batch: dict, max_stage: int, use_transport: bool, transport_mult: float,
               device: torch.device, ray_bank: nn.Module) -> torch.Tensor:
    """Stage-wise Huber loss, Sobolev term on the final map, and optional transport loss."""
    gh = batch["geom_hard"].float()
    dist = batch["dist"].float()
    conf_w = confidence_modulated_geometry_weight(gh, dist, batch["lm"].float())
    ray_conf = (1.0 / (1.0 + (dist / 5.0) ** 2)).detach()
    out_b1, out_b2, out_b3 = rayno_forward(model, batch, device, max_stage=max_stage, use_transport=use_transport)

    total = LOSS_WEIGHTS["b1"] * modulated_huber(out_b1, batch["b1"], conf_w, reduction="none")
    if max_stage >= 2:
        total = total + LOSS_WEIGHTS["b2"] * modulated_huber(out_b2, batch["b2"], conf_w, reduction="none")
    if max_stage == 3:
        l_b3 = modulated_huber(out_b3, batch["b3"], conf_w, reduction="none")
        l_sob = distance_modulated_sobolev(out_b3, batch["b3"], batch["lm"], dist_raw=dist, r_scale=5.0, reduction="none")
        total = total + LOSS_WEIGHTS["b3"] * l_b3 + LOSS_WEIGHTS["sob"] * l_sob

    if use_transport:
        pairs = [(1, out_b1, batch["low"])]
        if max_stage >= 2:
            pairs.append((2, out_b2, out_b1.detach()))
        if max_stage == 3:
            pairs.append((3, out_b3, out_b2.detach()))
        for k, pred, prev in pairs:
            pred_ray = ray_bank.compact_delta(pred, prev)
            weight = batch[f"ray_b{k}_w"].float() * ray_conf
            total = total + transport_mult * LOSS_WEIGHTS[f"ray{k}"] * weighted_masked_feature_huber(
                pred_ray, batch[f"ray_b{k}_feat"].float(), batch["lm"], weight, delta=0.05, reduction="none")

    weight = batch.get("coverage_quality")
    if weight is None:
        weight = torch.ones_like(total)
    return (total * weight.to(total)).mean()


@torch.no_grad()
def predict_db(model: nn.Module, batch: dict, model_name: str, device: torch.device) -> torch.Tensor:
    """Final-stage prediction in dB, clipped to the valid range."""
    if model_name == "rayno":
        _, _, out = rayno_forward(model, batch, device)
    else:
        _, _, out = model(batch["x"], max_stage=3)
    return torch.clamp(denorm_db(out.float()), min=FLOOR_DB, max=DB_MAX)


@torch.no_grad()
def validate(model: nn.Module, dataset, model_name: str, batch_size: int, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, refs, masks = [], [], []
    for batch in dataset.get_batches(batch_size=batch_size, shuffle=False):
        pred_db = predict_db(model, batch, model_name, device)
        ref_db = batch["b3_u"]
        mask = torch.isfinite(ref_db) & (ref_db > FLOOR_DB + 1e-3)
        preds.append(torch.nan_to_num(pred_db, nan=FLOOR_DB).cpu().numpy().squeeze(1))
        refs.append(torch.where(torch.isfinite(ref_db), ref_db, torch.full_like(ref_db, FLOOR_DB)).cpu().numpy().squeeze(1))
        masks.append(mask.cpu().numpy().squeeze(1))
    return compute_cv_metrics(np.concatenate(preds), np.concatenate(refs), np.concatenate(masks), device=device, batch_size=batch_size)


def train(args: argparse.Namespace) -> None:
    device = configure_device()
    set_seed(args.seed)
    train_np, val_np, _, stats = load_data_splits(Path(args.data_root), max_train_shards=args.max_train_shards, max_val_shards=args.max_val_shards)
    set_norm_stats(stats.mu_train, stats.sigma_train)
    constants = build_runtime_constants(train_np, val_np, stats)
    model_name = args.model.lower()
    model = build_model(model_name).to(device)
    print(f"model={model_name} trainable_params={count_trainable_parameters(model):,}")

    if model_name == "rayno":
        batch_size = args.batch_size or BATCH_SIZE
        epochs = args.epochs or EPOCHS
        lr = args.lr or BASE_LR
        train_ds = RayNODataset(train_np, device=device, has_ultra=False)
        val_ds = RayNODataset(val_np, device=device, has_ultra=True)
        precompute_rayno_features(train_ds, device=device, with_targets=True, chunk=args.precompute_chunk)
        precompute_rayno_features(val_ds, device=device, with_targets=False, chunk=args.precompute_chunk)
        optimizer = make_optimizer(model, lr=lr, weight_decay=WEIGHT_DECAY)
        ray_bank = make_ray_bank().to(device)
        polish_start, clip = POLISH_START_EPOCH, GRAD_CLIP_NORM
    else:
        cfg = BASELINE_CONFIGS[model_name]
        batch_size = args.batch_size or cfg.batch_size
        epochs = args.epochs or cfg.epochs
        lr = args.lr or cfg.lr
        train_ds = BaselineDataset(train_np, constants, device=device, has_ultra=False)
        val_ds = BaselineDataset(val_np, constants, device=device, has_ultra=True)
        optimizer = make_optimizer(model, lr=lr, weight_decay=cfg.weight_decay)
        polish_start, clip = cfg.polish_start_epoch, cfg.grad_clip_norm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_rmse, best_epoch, rows = float("inf"), -1, []
    for epoch in range(epochs):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = lr * lr_multiplier(epoch, polish_start=polish_start)
        if model_name == "rayno":
            max_stage, use_transport, transport_mult = stage_schedule(epoch)

        loss_sum, n_batches = 0.0, 0
        for batch in train_ds.get_batches(batch_size=batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            if model_name == "rayno":
                loss = rayno_loss(model, batch, max_stage, use_transport, transport_mult, device, ray_bank)
            else:
                _, _, pred = model(batch["x"], max_stage=3)
                loss = masked_huber(pred, batch["b3"], batch["lm"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1

        metrics = validate(model, val_ds, model_name, batch_size, device)
        rows.append({"epoch": epoch + 1, "loss": loss_sum / max(n_batches, 1), **metrics})
        if metrics["RMSE(dB)"] < best_rmse:
            best_rmse, best_epoch = metrics["RMSE(dB)"], epoch + 1
            torch.save({
                "model": model_name,
                "model_state_dict": model.state_dict(),
                "epoch": best_epoch,
                "stats": {"mu_train": stats.mu_train, "sigma_train": stats.sigma_train},
                "runtime_constants": constants,
            }, out_dir / "best.pt")
        with (out_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"epoch {epoch + 1:3d}  loss {rows[-1]['loss']:.4f}  val RMSE {metrics['RMSE(dB)']:.3f} dB  val MAE {metrics['MAE(dB)']:.3f} dB")

    summary = {"model": model_name, "best_epoch": best_epoch, "best_val_rmse_db": best_rmse,
               "trainable_params": count_trainable_parameters(model)}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RayNO or a baseline.")
    parser.add_argument("--model", required=True, choices=MODEL_ORDER)
    parser.add_argument("--data-root", required=True, help="Folder with train/, val/ and test/ shard folders.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-shards", type=int, default=None)
    parser.add_argument("--max-val-shards", type=int, default=None)
    parser.add_argument("--precompute-chunk", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
