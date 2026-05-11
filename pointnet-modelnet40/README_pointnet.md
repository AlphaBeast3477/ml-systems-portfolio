# PointNet — ModelNet40: 3D Point Cloud Classification & Quantization

From-scratch PyTorch implementation of PointNet for 40-class 3D object classification on ModelNet40, with full AIMET INT8 post-training quantization pipeline and on-device export. Includes mixed precision training, calibration design, and a calibration bias investigation.

---

## Pipeline Overview

```
point_cloud_playground.ipynb
    ├── Architecture implementation
    ├── Preprocessing & augmentation
    ├── Mixed precision training (AMP)
    ├── AIMET INT8 quantization
    │       └── Calibration bias investigation & fix
    └── ONNX export + deployment artifacts
```

---

## Architecture

- **SharedMLP:** Pointwise MLP (3 → 64 → 128 → 1024) applied identically across all N points
- **Global max pooling:** Aggregates per-point features into a 1024-dim global descriptor — makes PointNet permutation invariant to point ordering
- **Classifier head:** 1024 → 512 → 256 → 40 with BatchNorm, ReLU, Dropout (0.3)
- **BatchNorm applied with transpose trick** to handle (B, N, C) point cloud tensor shape correctly

---

## Preprocessing & Augmentation

- **Unit sphere normalization:** Center by mean, scale by max L2 norm — translation and scale invariant
- **Random Y-axis rotation:** ±30° rotation matrix applied per sample
- **Gaussian jitter:** `randn * 0.02`, clamped to ±0.05 to prevent outliers

---

## Training

| Setting | Value |
|---|---|
| Optimizer | Adam (lr=0.0001) |
| Epochs | 200 |
| Batch size | 32 |
| Points per sample | 1024 |
| Mixed precision | PyTorch AMP (GradScaler + autocast) |
| Gradient clipping | max_norm=1.0 |
| NaN guard | Skips corrupted batches, zeroes gradients |

---

## Results

| Stage | Accuracy | Notes |
|---|---|---|
| FP32 baseline | 87.07% | ModelNet40 test set, 40 classes |
| INT8 — AIMET PTQ | 86.63% | 0.44% accuracy drop |

---

## Quantization Pipeline & Calibration Investigation

**Calibration set design:** Stratified sampling — 12 samples × 40 classes (480 total)

**Key finding during validation:**

An initial calibration run used the first 500 samples from the dataset without checking label distribution. This produced a single-class calibration set (class 0: bathtubs only). Despite this severe bias, the model only dropped 1.53% — demonstrating strong generalization across the other 39 classes.

After identifying the bias and switching to the stratified calibration set, the real accuracy drop fell to **0.44%** — confirming the architecture's robustness to quantization on irregular 3D geometry.

| Calibration Strategy | INT8 Accuracy | Drop vs FP32 |
|---|---|---|
| Biased (class 0 only) | 86.17% | 1.53% |
| Stratified (12 per class) | 86.63% | 0.44% |

**Why 0.44% is a strong result:** PointNet processes irregular 3D point distributions with no spatial structure assumptions. The global max pooling operation is sensitive to activation range — yet INT8 quantization with correct calibration preserves nearly all accuracy, indicating clean weight distributions throughout the network.

---

## Export & Deployment Artifacts

- `PointNet_quantized.onnx` — quantized model for deployment
- `PointNet_quantized.encodings` — AIMET per-layer encoding ranges
- `Pt_Cloud_input_0.raw` — sample input in raw float32 format
- `Pt_Cloud_input_list.txt` — input manifest for on-device converter

### Inference Latency

| Target | Latency |
|---|---|
| RTX 3050Ti GPU | 0.696ms |

---

## How to Run

```bash
pip install torch torch-geometric aimet-torch
# Open in Jupyter
jupyter notebook point_cloud_playground.ipynb
```

ModelNet40 downloads automatically via `torch-geometric` on first run.

---

## Dependencies

```
torch
torch-geometric
aimet-torch
numpy
```
