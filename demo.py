"""Run the released RayNO weights on the bundled sample scenes.

    python demo.py

Prints the per-scene error against the high-fidelity reference and saves a
comparison figure to assets/demo.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rayno import RayNODataset, denorm_db, load_checkpoint, load_shards_to_numpy, precompute_rayno_features, rayno_forward
from rayno.config import DB_MAX, FLOOR_DB


def masked_rmse(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred[mask] - ref[mask]) ** 2)))


def save_figure(path: Path, rows: list[dict], n_show: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ["Low-fidelity input", "Training label", "RayNO", "High-fidelity reference", "|RayNO - reference|"]
    rows = rows[:n_show]
    fig, axes = plt.subplots(len(rows), 5, figsize=(13.0, 2.75 * len(rows) + 0.8), squeeze=False, constrained_layout=True)
    vmin, vmax = -120.0, -30.0
    for r, row in enumerate(rows):
        maps = [row["low"], row["label"], row["pred"], row["ref"]]
        for c, img in enumerate(maps):
            ax = axes[r, c]
            im = ax.imshow(np.where(row["mask"], img, np.nan), cmap="magma", vmin=vmin, vmax=vmax)
            ax.plot(*row["tx"][::-1], marker="*", markersize=11, color="white", markeredgecolor="black")
        err = np.where(row["mask"], np.abs(row["pred"] - row["ref"]), np.nan)
        im_err = axes[r, 4].imshow(err, cmap="viridis", vmin=0.0, vmax=10.0)
        axes[r, 0].set_ylabel(f"scene {row['scene']}", fontsize=10)
        axes[r, 1].set_xlabel(f"RMSE {row['rmse_label']:.2f} dB", fontsize=9)
        axes[r, 2].set_xlabel(f"RMSE {row['rmse_pred']:.2f} dB", fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    for c, title in enumerate(titles):
        axes[0, c].set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes[:, :4], location="bottom", shrink=0.45, aspect=40, label="Path gain (dB)")
    fig.colorbar(im_err, ax=axes[:, 4], location="bottom", shrink=0.9, aspect=10, label="Absolute error (dB)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="RayNO demo on the sample scenes.")
    parser.add_argument("--checkpoint", default="checkpoints/rayno_indoor.pt")
    parser.add_argument("--data", default="data/sample")
    parser.add_argument("--figure", default="assets/demo.png")
    parser.add_argument("--num-figure-rows", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, device=device)
    raw = load_shards_to_numpy(Path(args.data), split="test", has_ultra=True)
    dataset = RayNODataset(raw, device=device, has_ultra=True)
    precompute_rayno_features(dataset, device=device, with_targets=False)

    preds = []
    for batch in dataset.get_batches(batch_size=8, shuffle=False):
        _, _, out = rayno_forward(model, batch, device)
        preds.append(torch.clamp(denorm_db(out), FLOOR_DB, DB_MAX).squeeze(1).cpu().numpy())
    pred = np.concatenate(preds)

    rows = []
    print(f"{'scene':>6} {'label RMSE (dB)':>16} {'RayNO RMSE (dB)':>16}")
    for i in range(pred.shape[0]):
        ref = raw["b3_ultra_db"][i]
        mask = np.isfinite(ref) & (ref > FLOOR_DB + 1e-3)
        label = raw["b3_db"][i]
        row = {
            "scene": int(raw["scene_id"][i]) if "scene_id" in raw else i,
            "low": raw["low_db"][i], "label": label, "pred": pred[i], "ref": ref, "mask": mask,
            "tx": np.unravel_index(np.argmin(raw["dist_map_3d"][i]), ref.shape),
            "rmse_label": masked_rmse(label, ref, mask),
            "rmse_pred": masked_rmse(pred[i], ref, mask),
        }
        rows.append(row)
        print(f"{row['scene']:>6} {row['rmse_label']:>16.2f} {row['rmse_pred']:>16.2f}")
    all_label = np.mean([r["rmse_label"] for r in rows])
    all_pred = np.mean([r["rmse_pred"] for r in rows])
    print(f"{'mean':>6} {all_label:>16.2f} {all_pred:>16.2f}")

    save_figure(Path(args.figure), rows, args.num_figure_rows)
    print(f"saved {args.figure}")


if __name__ == "__main__":
    main()
