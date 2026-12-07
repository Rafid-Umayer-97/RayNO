# RayNO: Physics-Unrolled Neural Operator for Accelerating High-Fidelity Wireless Ray Tracing

Rafid Umayer Murshed, Saif Ur Rahman, Mingyue Tang, Elahe Soltanaghai

University of Illinois Urbana-Champaign

**NeurIPS 2026** &nbsp;|&nbsp; [Paper](https://arxiv.org/abs/2608.18495) &nbsp;|&nbsp; [Dataset](https://drive.google.com/file/d/1ANkbW4GzlYpTHCv20SVnP6NRxvwqQ9Iz/view?usp=sharing) &nbsp;|&nbsp; [Pretrained weights](checkpoints/rayno_indoor.pt)

<p align="center">
  <img src="assets/teaser.png" width="95%">
</p>

A converged indoor radio map from a ray tracer takes tens of seconds to simulate, and planning a single building can require thousands of them. RayNO (Ray-tracing Neural Operator) predicts the converged output of the ray tracer from one cheap, low-fidelity run of the same simulator together with the floorplan geometry and materials. It is trained only on finite-ray labels that still contain Monte Carlo noise, and it never sees the high-fidelity reference during training. On unseen floorplans it reduces the cost of a high-fidelity map from about 28 s to 0.11 s.

This repository contains the RayNO model, the pretrained indoor checkpoint, a small set of sample scenes, and training and evaluation code for RayNO and several baselines.

## Method

<p align="center">
  <img src="assets/architecture.png" width="95%">
</p>

RayNO refines the field in three stages that follow the order in which a ray tracer adds propagation effects:

1. **Specular stage.** A spectral and wavelet operator corrects the reflected field from the low-fidelity input.
2. **Diffraction stage.** Oriented filters conditioned on wall edges and shadow boundaries add the diffracted field around corners.
3. **Scattering stage.** A material-conditioned block adds diffuse scattering.

Each stage is supervised with a label of matching physical complexity (specular only, then with diffraction, then with scattering). The paper also proves that when the label error is conditionally unbiased, the learned operator can end up closer to the high-fidelity reference than the labels it was trained on, and checks this condition in the simulator with repeated independent ray seeds.

## Results

Test-set results against the high-fidelity reference (10<sup>8</sup> rays). All models are trained on intermediate-fidelity labels (10<sup>6</sup> rays). Numbers are taken from Table 1 of the paper.

| Model | Outage F1 &uarr; | Fading ratio (&rarr;1) | Tail error (5%) &darr; | RMSE (dB) &darr; | MAE (dB) &darr; | SSIM &uarr; |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Training labels | 0.172 | 1.782 | 1.661 | 14.012 | 5.486 | 0.725 |
| CNN | 0.490 | 0.799 | 1.043 | 4.798 | 3.152 | 0.904 |
| U-Net | 0.178 | 0.815 | 0.448 | 3.851 | 2.326 | 0.919 |
| ResNet | 0.107 | 0.761 | 0.531 | 4.228 | 2.692 | 0.905 |
| ViT | 0.017 | 1.495 | 0.145 | 15.310 | 6.188 | 0.652 |
| NeRF<sup>2</sup> | 0.026 | 0.695 | 1.724 | 5.670 | 3.041 | 0.857 |
| RadioUNet | 0.000 | 0.314 | 9.356 | 10.327 | 5.960 | 0.840 |
| GeNeRT | 0.000 | 0.608 | 1.405 | 5.620 | 3.932 | 0.857 |
| WiGATr | 0.002 | 1.517 | 0.559 | 16.305 | 6.807 | 0.643 |
| FNO | 0.025 | 0.750 | 0.690 | 4.045 | 2.362 | 0.903 |
| TFNO | 0.018 | 0.715 | 0.805 | 4.125 | 2.280 | 0.912 |
| UNO | 0.030 | 0.710 | 0.592 | 4.384 | 2.631 | 0.898 |
| SFNO | 0.111 | 0.719 | 0.556 | 4.467 | 2.633 | 0.891 |
| CoDA-NO | 0.040 | 0.501 | 2.080 | 7.153 | 4.776 | 0.775 |
| WNO | 0.191 | 0.809 | 0.373 | 3.982 | 2.414 | 0.913 |
| **RayNO** | **0.820** | **1.013** | **0.100** | **3.471** | **2.086** | **0.928** |

<p align="center">
  <img src="assets/qualitative.png" width="95%">
</p>

## Installation

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.13 and PyTorch 2.14. RayNO and the CNN, U-Net, ResNet, FNO and WNO baselines need only PyTorch, NumPy and Matplotlib. The TFNO, UNO and SFNO baselines also need `neuraloperator` and `torch-harmonics`, and the LPIPS/DISTS metrics need `piq`.

## Quick start

```bash
python demo.py
```

This loads `checkpoints/rayno_indoor.pt`, runs RayNO on the eight test scenes in `data/sample/`, prints the per-scene RMSE of the training label and of RayNO against the high-fidelity reference, and writes the figure below to `assets/demo.png`. It runs on a CPU in under a minute.

<p align="center">
  <img src="assets/demo.png" width="95%">
</p>

The eight sample scenes are for illustration; reported numbers are computed on the full test split.

To use the model from Python:

```python
import torch
from rayno import RayNODataset, denorm_db, load_checkpoint, load_shards_to_numpy, precompute_rayno_features, rayno_forward

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _ = load_checkpoint("checkpoints/rayno_indoor.pt", device=device)

raw = load_shards_to_numpy("data/sample", split="test", has_ultra=True)
data = RayNODataset(raw, device=device, has_ultra=True)
precompute_rayno_features(data, device=device, with_targets=False)

batch = next(data.get_batches(batch_size=4, shuffle=False))
with torch.no_grad():
    specular, diffraction, full = rayno_forward(model, batch, device)
radio_map_db = denorm_db(full)          # (4, 1, 128, 128) path gain in dB
```

## Data

The indoor dataset used in the paper is available [here](https://drive.google.com/file/d/1ANkbW4GzlYpTHCv20SVnP6NRxvwqQ9Iz/view?usp=sharing). Radio maps were generated with Sionna RT at 5.5 GHz on procedurally generated 15 m &times; 15 m floorplans and rasterised to 128 &times; 128 pixels.

The loader expects the following layout:

```
data_root/
  train/  train_shard_00000.npz  train_shard_00000_materials.npz  ...
  val/    test_shard_00000.npz   test_shard_00000_materials.npz   ...
  test/   test_shard_00000.npz   test_shard_00000_materials.npz   ...
```

Each shard holds `N` scenes. All maps are `float32` arrays of shape `(N, 128, 128)`; pixels with no received power are set to -150 dB.

| Key | Shape | Description |
|:--|:--|:--|
| `low_db` | (N, 128, 128) | Low-fidelity input: 10<sup>4</sup> rays, single-bounce specular |
| `b1_db` | (N, 128, 128) | Stage-1 label: specular paths, 10<sup>6</sup> rays |
| `b2_db` | (N, 128, 128) | Stage-2 label: specular and diffraction, 10<sup>6</sup> rays |
| `b3_db` | (N, 128, 128) | Stage-3 label: specular, diffraction and scattering, 10<sup>6</sup> rays |
| `b3_ultra_db` | (N, 128, 128) | High-fidelity reference, 10<sup>8</sup> rays (validation and test only) |
| `sdf_map` | (N, 128, 128) | Signed distance field of the floorplan (m) |
| `dist_map_3d` | (N, 128, 128) | 3-D distance from the transmitter to each receiver pixel (m) |
| `plane_center` | (N, 3) | Centre of the receiver plane; the third entry is the receiver height (m) |
| `material_map` | (N, 128, 128) | In `*_materials.npz`. 0 free space, 1 plasterboard, 2 concrete, 3 metal |

Training uses `b1_db`, `b2_db` and `b3_db`; `b3_ultra_db` is only used for validation and testing.

## Training and evaluation on your own data

Once your data follows the format above:

```bash
# RayNO
python train.py --model rayno --data-root /path/to/data --out-dir runs/rayno
python evaluate.py --checkpoint runs/rayno/best.pt --data-root /path/to/data --out-dir results/rayno

# A baseline
python train.py --model unet --data-root /path/to/data --out-dir runs/unet
python evaluate.py --checkpoint runs/unet/best.pt --data-root /path/to/data --out-dir results/unet
```

`train.py` keeps the checkpoint with the lowest validation RMSE. `evaluate.py` writes overall metrics to `metrics.json` (RMSE, MAE, SSIM, outage precision/recall/F1, cell-edge spectral-efficiency error and others) and per-map errors to `per_map_metrics.csv`. Default hyperparameters are in `rayno/config.py`.

If your data has only one label fidelity, `b1_db`, `b2_db` and `b3_db` can all be set to the same map. The staged supervision is then lost, but the rest of the pipeline is unchanged.

## Baselines

All baselines take the same 9-channel input (low-fidelity map, SDF, transmitter distance, one-hot materials, transmitter and receiver heights) and predict a residual on the low-fidelity map.

| Key | Model | Extra dependency |
|:--|:--|:--|
| `cnn` | Plain CNN | |
| `unet` | U-Net | |
| `resnet` | ResNet | |
| `fno` | FNO | |
| `wno` | WNO (Haar wavelets) | |
| `tfno` | TFNO | `neuraloperator` |
| `uno` | UNO | `neuraloperator` |
| `sfno` | SFNO | `neuraloperator`, `torch-harmonics<0.9` |

## Repository structure

```
RayNO/
├── rayno/
│   ├── model.py        RayNO network and its building blocks
│   ├── features.py     fixed geometry, material and ray-evidence features
│   ├── data.py         shard loading, normalisation and datasets
│   ├── losses.py       stage-wise and Sobolev losses
│   ├── metrics.py      image and wireless metrics
│   ├── registry.py     model construction and checkpoint loading
│   └── config.py       default hyperparameters
├── baselines/          baseline models
├── checkpoints/        pretrained RayNO weights (2.50M parameters)
├── data/sample/        eight test scenes for the demo
├── assets/             figures
├── tests/              smoke tests (pytest)
├── demo.py
├── train.py
└── evaluate.py
```

## Citation

```bibtex
@inproceedings{murshed2026rayno,
  title     = {Physics-Unrolled Neural Operator for Accelerating High-Fidelity Wireless Ray Tracing},
  author    = {Murshed, Rafid Umayer and Rahman, Saif Ur and Tang, Mingyue and Soltanaghai, Elahe},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgements

This work was partially funded by Intel. Radio maps were generated with [Sionna RT](https://github.com/NVlabs/sionna). The TFNO, UNO and SFNO baselines use the [neuraloperator](https://github.com/neuraloperator/neuraloperator) library.

## Contact

Rafid Umayer Murshed (rum3@illinois.edu)

## License

This project is released under the [MIT License](LICENSE).
