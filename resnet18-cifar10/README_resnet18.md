# ResNet18 — CIFAR-10: Training, Quantization & TensorRT Deployment

From-scratch PyTorch implementation of ResNet18 on CIFAR-10, with a complete post-training quantization pipeline through AIMET and TensorRT INT8 engine deployment. Covers the full ML systems loop: architecture → training → PTQ → ONNX export → TRT engine → PyCUDA inference with latency measurement.

---

## Pipeline Overview

```
build_resnet18_cifar10.py   # Architecture + training (FP32)
        ↓
quantize_resnet.py          # AIMET PTQ: CLE + INT8 calibration + ONNX export
        ↓
quantization_methods.py     # AdaRound 4-bit stress test
        ↓
build_trt_engine.py         # TensorRT INT8 engine from ONNX
        ↓
run_inference.py            # PyCUDA inference runner with latency timing
```

---

## Architecture

- **CIFAR-10 optimized stem:** 3×3 conv (stride 1) replacing the standard 7×7 (stride 2) — preserves spatial resolution on 32×32 inputs
- **BasicBlock** with projection shortcuts for dimension-matching residual connections
- **4 stages:** [64, 128, 256, 512] channels, 2 blocks each
- Global average pooling → linear classifier (10 classes)

---

## Training

| Setting | Choice | Reasoning |
|---|---|---|
| Optimizer | SGD (momentum 0.9, wd 5e-4) | Better generalization than Adam; step size naturally slows near minima |
| Scheduler | CosineAnnealingLR (T_max=200) | Smoother decay than MultiStepLR; avoids jagged accuracy oscillation at fixed intervals |
| Epochs | 200 | |
| Batch size | 128 | |
| Augmentation | RandomCrop(32, padding=4), RandomHorizontalFlip | |

---

## Results

| Stage | Accuracy | Notes |
|---|---|---|
| FP32 baseline | 95.66% | Best checkpoint over 200 epochs |
| INT8 — AIMET PTQ | 95.70% | Negative drop: CLE smoothed weight distributions during calibration |
| INT4 — AdaRound (baseline) | ~80% | Aggressive compression stress test |
| INT4 — AdaRound + percentile calibration | ~88% | Discarding top/bottom 1% activation outliers recovers ~8% |

---

## Quantization Pipeline (`quantize_resnet.py`)

1. **Cross-Layer Equalization (CLE):** Balances weight ranges across adjacent conv layers before quantization — the primary reason INT8 outperforms FP32 baseline
2. **AIMET QuantizationSimModel:** `default_output_bw=8`, `default_param_bw=8`, `post_training_tf_enhanced` scheme
3. **Calibration:** 10 batches from CIFAR-10 training set — sufficient for PTQ range estimation
4. **Export:** ONNX model + `.encodings` file for deployment

## 4-bit Stress Test (`quantization_methods.py`)

- **AdaRound:** Learned rounding optimization per layer — minimizes reconstruction error vs. standard round-to-nearest
- **4-bit simulation:** `default_output_bw=4`, `default_param_bw=4`
- Demonstrates quantization robustness limits and calibration recovery strategies

---

## TensorRT Deployment (`build_trt_engine.py` + `run_inference.py`)

- Custom `CIFAR10Calibrator` implementing `trt.IInt8MinMaxCalibrator` — loads and normalizes CIFAR-10 batches for TRT INT8 calibration
- Builds INT8 TRT engine from ONNX via `builder.build_serialized_network`
- Calibration cache written to disk to avoid rebuilding on subsequent runs
- `run_inference.py` uses PyCUDA for async H2D/D2H memory transfers and times kernel execution

### Deployment Latency

| Target | Latency |
|---|---|
| x86 CPU (AIMET sim) | 8.1ms |
| RTX 3050Ti — TRT INT8 engine | 0.696ms |

Deployment threshold target: **< 10ms** ✓

---

## How to Run

### Training
```bash
pip install torch torchvision
python build_resnet18_cifar10.py
# Saves best model to resnet18_cifar10.pth
```

### INT8 Quantization
```bash
pip install aimet-torch
python quantize_resnet.py
# Outputs: resnet18_quantized.onnx, resnet18_quantized.encodings
```

### 4-bit AdaRound
```bash
python quantization_methods.py
```

### TensorRT Engine Build
```bash
pip install tensorrt pycuda
python build_trt_engine.py
# Outputs: resnet18_int8.trt
```

### Inference
```bash
python run_inference.py
# Prints: prediction, logits, latency in ms
```

---

## Dependencies

```
torch
torchvision
aimet-torch
tensorrt
pycuda
numpy
```

See `requirements.txt` for pinned versions.
