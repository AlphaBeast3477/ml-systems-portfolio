# ML Systems Portfolio

End-to-end ML engineering work covering model implementation from scratch, training, post-training quantization, and on-device deployment. Each project covers the full loop: architecture → training → INT8 quantization via AIMET → latency validation.

---

## Projects

### [ResNet18 — CIFAR-10](./resnet18-cifar10/)
Image classification with INT8 quantization and x86 CPU deployment.
- **95.66% FP32** → **95.70% INT8** (negative accuracy drop via Cross-Layer Equalization)
- x86 CPU inference: **8.1ms** | GPU inference: **0.696ms**
- 4-bit stress test: 80% baseline → **88% recovered** via percentile calibration

### [PointNet — ModelNet40](./pointnet-modelnet40/)
3D point cloud classification with AIMET quantization on irregular geometry.
- **87.07% FP32** → **86.63% INT8** (0.44% accuracy drop)
- Stratified calibration design with calibration bias identification and correction
- Mixed precision training (AMP) with gradient clipping

---

## Stack
PyTorch · AIMET · torch-geometric · Python · CUDA
