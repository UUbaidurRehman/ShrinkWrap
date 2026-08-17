# ShrinkWrap on Intel — OpenVINO kit

The Intel counterpart to the `jetson/` kit. Runs on any Intel laptop — no
special hardware — so this is where you get **real measured edge numbers now**,
before the Jetson is available.

## The idea, same as everywhere

The portable `.onnx` from Notebook D is the hand-off. OpenVINO re-optimises and
re-quantises it for Intel silicon:

```
shrinkwrap_s1c_simplified.onnx  ──►  OpenVINO IR (.xml + .bin)  ──►  CPU / iGPU / NPU
        (from Notebook D)              convert_and_quantize.py         ov_benchmark.py
```

The S2 CPU-INT8 `.pt` model does **not** come here — that INT8 was for x86
fbgemm kernels. OpenVINO's NNCF builds its own INT8 from the FP32 ONNX. The
concept transfers, the artifact doesn't (same rule as the Jetson).

## Files

| File | Role | Jetson equivalent |
|---|---|---|
| `convert_and_quantize.py` | ONNX → FP32/FP16/INT8 IR | `build_engines.sh` |
| `ov_benchmark.py` | score IR, write CSV | `trt_benchmark.py` |

## Setup

```bash
python -m pip install --upgrade openvino nncf onnx torch torchvision pillow numpy
python -m pip install "networkx<3.5"    # NNCF's INT8 step needs networkx < 3.5
```

> **INT8 crashes with `DiGraph.__new__() takes from 1 to 2 positional arguments`?**
> That's an NNCF/networkx version clash — run the `networkx<3.5` line and re-run.
> FP32 and FP16 convert fine regardless; only the INT8 step needs it.

## Run

```bash
# 1. convert + INT8-quantise (INT8 needs val/ for calibration)
python convert_and_quantize.py --onnx shrinkwrap_s1c_simplified.onnx --data val/

# 2. benchmark each precision on your hardware
python ov_benchmark.py --model ov_models/r18_fp16.xml --device CPU --tag EDGE-ov-fp16 --data val/
python ov_benchmark.py --model ov_models/r18_int8.xml --device CPU --tag EDGE-ov-int8 --data val/
```

## Devices

`ov_benchmark.py` prints the devices your laptop exposes. Common ones:

| `--device` | What it is | Notes |
|---|---|---|
| `CPU` | Intel CPU | always available, start here |
| `GPU` | Intel integrated graphics | needs the GPU driver; big speedup for FP16 |
| `NPU` | Neural Processing Unit | only on Core Ultra chips; best perf/watt |

Try CPU first (guaranteed to work). If `GPU`/`NPU` show up in the device list,
benchmark them too — comparing CPU vs iGPU vs NPU on the *same* model is a
strong result in itself.

### "clCreateBufferWithProperties could not be located" popup

Harmless for CPU work. OpenVINO tried to load the Intel **GPU** plugin, but
your graphics driver's OpenCL runtime is too old to have that function, so
Windows shows a loader error. Your CPU run still completes. To make it go away
for CPU runs, this script no longer probes all devices — it compiles straight
onto the device you ask for. To actually *use* the iGPU, update the driver:
**Intel Arc & Iris Xe Graphics driver** (or via Intel Driver & Support
Assistant), then `--device GPU` will work.

## Expected story (confirm on your hardware)

- **FP16**: near-lossless accuracy, faster than FP32, works on every Intel device.
- **INT8**: fastest and smallest; keeps accuracy because NNCF calibrated on
  real Imagenette images.

Same lesson as the CPU and (coming) Jetson stages: lower precision buys speed,
and calibration is what protects accuracy.
