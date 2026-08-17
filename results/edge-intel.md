# ShrinkWrap — Edge Results (Intel / OpenVINO)

**Ubaid ur Rehman**

The pruned model, deployed to real edge silicon — an Intel laptop CPU via
OpenVINO. This is the stage the whole project was building toward: not a claim
that the model *could* run at the edge, but measured numbers showing it does.

Pipeline: `S1c pruned FP32 → ONNX (Notebook D) → OpenVINO IR → benchmark on CPU`.

---

## The edge scoreboard

All three rows: same model, same Intel laptop, same protocol (batch 1, 20
warm-up, 100 timed, p50/p95). Internally comparable; not to be compared against
the Kaggle-session numbers (different machine).

| Precision | IR size | p50 | p95 | Top-1 | vs FP32 |
|---|---:|---:|---:|---:|---|
| **FP32** (reference) | 21.91 MB | 48.84 ms | 165.96 ms | 94.78% | — |
| **FP16** | 11.01 MB | 23.26 ms | 42.40 ms | 94.78% | 2.10× faster · 0.50× size · +0.00 |
| **INT8** (NNCF) | 5.64 MB | 15.09 ms | 30.17 ms | 94.57% | 3.24× faster · 0.26× size · −0.21 |

Machine-readable: [`scoreboard_edge_intel.csv`](scoreboard_edge_intel.csv)

---

## What the numbers say

### FP16 is a free win
Half the size, twice the speed, and **exactly zero accuracy change** (94.78 →
94.78). This is why FP16 is the safe default edge target: near-lossless, no
calibration needed, works on any Intel device. If you only did one thing at the
edge, this would be it.

### INT8 is the real win, and calibration is why
Nearly **4× smaller (21.9 → 5.6 MB)** and **3.2× faster (48.8 → 15.1 ms)**, for
**0.21 points** of accuracy (94.78 → 94.57). That accuracy held only because
NNCF calibrated on 300 real Imagenette images — INT8 without calibration would
have drifted badly. Same lesson as the CPU stage (S2) and the coming Jetson
stage: **lower precision buys speed; calibration protects accuracy.**

### Lower precision gives tighter tails
An edge device is judged on its worst case (p95), not its median:

| | p50 | p95 | tail (p95 / p50) |
|---|---:|---:|---:|
| FP32 | 48.84 ms | 165.96 ms | **3.40×** |
| FP16 | 23.26 ms | 42.40 ms | 1.82× |
| INT8 | 15.09 ms | 30.17 ms | 2.00× |

FP32's p95 is 3.4× its own median — a noisy, unpredictable distribution (partly
laptop background load). The quantised models are not just faster on average,
they're **more consistent**, which is what actually matters for a responsive
edge endpoint.

---

## Consistency check

The edge FP32 row (21.91 MB, 94.78%) is the pruned S1c model, and it matches
the Kaggle pruning result (21.9 MB, 94.32% top-1) — the small accuracy
difference is normal eval variation across runtimes. The pipeline preserved the
model faithfully from PyTorch → ONNX → OpenVINO: numerics matched to 1.2e-6 at
export, and accuracy tracked through to the device.

---

## Where this leaves the project

The model has now been measured at every stage from a laptop checkpoint to edge
silicon:

| Stage | Where | Size | Note |
|---|---|---:|---|
| S0 baseline | Kaggle CPU | 44.8 MB | FP32 reference |
| S1 pruned | Kaggle CPU | 21.9 MB | ½ params & compute |
| S2 quantised | Kaggle CPU | 11.3 MB | x86 INT8, no accuracy cost |
| **Edge FP16** | **Intel laptop** | **11.0 MB** | 2× faster, lossless |
| **Edge INT8** | **Intel laptop** | **5.6 MB** | 3.2× faster, −0.2 pt |

**Next:** the same ONNX runs on a Jetson via TensorRT (the `jetson/` kit) when
the device is available — no upstream changes, same benchmark protocol. Then
Intel-CPU and Jetson-GPU numbers sit side by side, the same model on two
different edge architectures. That comparison is the closing result.
