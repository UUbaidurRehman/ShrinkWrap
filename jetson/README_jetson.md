# ShrinkWrap on the Edge — Jetson deployment kit

The plan for the short window you'll have the device. Everything here is
**ready to run on the Jetson**; nothing has been measured on hardware yet, and
the deck says so.

---

## The one idea that changes at the edge

The INT8 model you built for the endpoint (S2) **does not go to the Jetson.**
That INT8 was compiled for x86 CPU kernels (fbgemm) and has no meaning on a GPU.

At the edge the path is different:

```
S1c pruned FP32  ──►  ONNX (Notebook D)  ──►  TensorRT engine (on device)
     PyTorch              portable                FP16 / INT8, GPU-specific
```

TensorRT re-quantises the FP32 graph for the Jetson's own GPU. So the artifact
you carry to the device is `shrinkwrap_s1c_simplified.onnx`, not a `.pt`.

**A TensorRT engine is not portable.** It is compiled for one GPU and one
TensorRT version, so it must be built *on the Jetson*. The ONNX is portable;
the `.engine` is not. That's why `build_engines.sh` runs on the device.

---

## Toolchain (as of 2026)

| Board | JetPack | TensorRT | INT8? | Realistic target |
|---|---|---|---|---|
| **Orin Nano / NX** | 6.2 | 10.3 | yes (tensor cores) | INT8 + FP16 |
| **Xavier NX / AGX** | 5.x | 8.x | yes (+ DLA cores) | INT8 + FP16 |
| **Nano (original)** | 4.x | 8.0 | **no** INT8 tensor cores | **FP16 only** |

If you don't know the board yet, target **FP16** — it works on all of them,
needs no calibration, and is near-lossless. INT8 is the stretch goal.

---

## Steps for the device window

**Before the device arrives** (do now, off-device):

1. Run Notebook D → download `shrinkwrap_s1c_simplified.onnx`.
2. Copy this whole `jetson/` folder + the ONNX onto a USB stick.

**On the Jetson:**

```bash
# 1. build engines (FP32 reference, FP16, INT8-quick)
bash build_engines.sh shrinkwrap_s1c_simplified.onnx

# 2. benchmark each - fills scoreboard_edge.csv with real device numbers
python3 trt_benchmark.py --engine r18_fp32.engine --tag EDGE-fp32 --data val/
python3 trt_benchmark.py --engine r18_fp16.engine --tag EDGE-fp16 --data val/
python3 trt_benchmark.py --engine r18_int8.engine --tag EDGE-int8 --data val/
```

Bring a small `val/` folder (ImageFolder layout) for accuracy. Latency works
without it.

---

## Accurate INT8: the deprecated path vs the modern one

`build_engines.sh` step 3 uses `trtexec --int8` with **no calibration data**.
That gives a fast engine but unreliable accuracy — fine for a *latency* number,
not an accuracy one.

For real INT8 accuracy you calibrate. Two options, and this mirrors the
`torch.ao` → `torchao` deprecation from the CPU stage:

- **Implicit (deprecated in TensorRT 10.1):** an entropy calibrator feeds
  images at build time and TensorRT picks per-tensor scales.
  `trtexec --int8 --calib=cache.bin`. Simple, one command, but on the way out.
- **Explicit QDQ (recommended):** insert QuantizeLinear/DequantizeLinear nodes
  into the ONNX *off-device* (calibrate on Imagenette with NVIDIA ModelOpt or
  `pytorch-quantization`), then `trtexec --int8` just builds the pre-quantised
  graph. More control, portable, and the direction NVIDIA is pushing.

For the short device window, do **FP16 first** (guaranteed win), then INT8-quick
for a latency figure, and only attempt explicit-QDQ INT8 if time allows.

---

## What "success" looks like

The edge scoreboard row you're trying to fill:

| tag | engine size | p50 | p95 | top-1 |
|---|---|---|---|---|
| EDGE-fp32 | — | — | — | — |
| EDGE-fp16 | — | *(faster)* | — | *(≈ baseline)* |
| EDGE-int8 | — | *(fastest)* | — | *(needs calib)* |

Expected story, to be confirmed on hardware: FP16 gives a large speedup over
FP32 at essentially no accuracy cost; INT8 goes further on latency but only
keeps accuracy with proper calibration. Same lesson as the CPU stage, new
hardware.
