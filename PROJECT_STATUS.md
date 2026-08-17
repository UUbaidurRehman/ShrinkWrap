# ShrinkWrap — Project Status

*What has been done, what it means, and what comes next.*

---

## What this project is

ShrinkWrap answers a question most machine-learning courses skip: **what happens
to a model after it's trained?** A trained checkpoint is a 45 MB file that only
runs on the laptop that made it. Turning that into something small enough to
ship, fast enough to answer a request, and portable enough to run on other
hardware is a separate discipline — and that discipline is the whole project.

The model itself is deliberately ordinary: a ResNet-18 image classifier
fine-tuned on Imagenette (10 everyday ImageNet classes). It is a vehicle, not
the point. The point is taking that one model down a fixed pipeline and
**measuring the exact cost of every step** under one consistent protocol, so
every number is comparable and nothing is assumed.

---

## The pipeline, and what has been measured

The project is structured as a ladder. The same model is scored at each rung by
the same benchmark harness (batch size 1, 20 warm-up iterations, 100 timed
iterations, median and 95th-percentile latency).

| Stage | What changed | Size | Top-1 | Status |
|---|---|---:|---:|---|
| **S0 — Baseline** | Trained FP32 model | 44.8 MB | 97.45% | done |
| **S1 — Pruning** | Removed 30% of channels, fine-tuned | 21.9 MB | 94.32% | done |
| **S2 — Quantisation** | INT8 weights (x86 CPU) | 11.3 MB | 97.55% | done |
| **S3 — ONNX export** | Portable graph, Conv+BN folded | 20.8 MB | — | done |
| **Edge — Intel** | OpenVINO FP16 & INT8 on laptop CPU | 5.6 MB | 94.57% | **done** |
| **Edge — Jetson** | TensorRT FP16 & INT8 on device | — | — | pending |

Everything down to and including the Intel edge deployment is complete and
measured. Only the Jetson remains, and it is blocked only on device access, not
on any unsolved problem.

### What each completed stage established

**S0 (baseline)** set the reference: 44.8 MB, 97.45% accuracy on the validation
set. Every later claim is measured against this.

**S1 (pruning)** removed whole channels from the network and then fine-tuned to
recover. This halved both the parameter count (11.2 M → 5.5 M) and the compute
(1.82 → 0.91 GMACs) for about three points of accuracy. It also proved the
single most important lesson in model compression: *unstructured* pruning
(zeroing individual weights) shrinks the download but gives no speedup, because
the zeros are still multiplied; only *structured* pruning (removing whole
channels) actually makes the model faster. This distinction is measured, not
asserted — the GMACs count stayed flat for unstructured and dropped for
structured.

**S2 (quantisation)** stored each weight in 8 bits instead of 32, giving a 4×
size reduction on CPU with no measurable accuracy loss. Crucially, the parameter
count did not change — quantisation shrinks *how each number is stored*, whereas
pruning shrinks *how many numbers there are*. Two different mechanisms, tracked
in two different columns of the scoreboard.

**S3 (ONNX export)** converted the pruned model into ONNX, the portable format
that every edge runtime can read. The exported graph matched the original
PyTorch model to within one-millionth of a decimal, confirming the conversion
changed nothing about the model's behaviour. This is the bridge to any hardware.

**Edge — Intel** is the milestone. Using OpenVINO (Intel's inference toolkit),
the pruned model was converted and re-quantised for Intel silicon and benchmarked
on an ordinary laptop CPU — meaning the laptop *is* the edge device, with no
special hardware required.

---

## The Intel edge result

Three precisions, same model, same laptop, same protocol:

| Precision | Size | p50 latency | p95 latency | Top-1 | vs FP32 |
|---|---:|---:|---:|---:|---|
| FP32 (reference) | 21.9 MB | 48.8 ms | 166 ms | 94.78% | — |
| FP16 | 11.0 MB | 23.3 ms | 42 ms | 94.78% | 2.1× faster, 0 accuracy lost |
| INT8 | 5.6 MB | 15.1 ms | 30 ms | 94.57% | 3.2× faster, −0.2 pt |

Three things stand out. FP16 is a free win — half the size and twice the speed
for *exactly zero* accuracy change, which is why it is the safe default for any
Intel device. INT8 is the real win — nearly four times smaller and over three
times faster, holding accuracy to within a fifth of a point because NNCF
calibrated on real images. And lower precision produces *tighter* latency tails:
FP32's worst case is 3.4× its median, while INT8's is only 2×, meaning the
quantised model is not just faster on average but more predictable — which
matters more at the edge than in the cloud.

---

## The end-to-end story

Put together, the model travelled from a 44.8 MB cloud-trained checkpoint to a
5.6 MB INT8 model running on laptop silicon — roughly **8× smaller overall**,
while holding accuracy in the mid-90s. More importantly, every step of that
journey is backed by a measured number produced under an identical protocol, so
the trade-offs are demonstrable rather than claimed. That measured, end-to-end
path is the deliverable.

---

## Next steps

### 1. Jetson deployment (the main remaining stage)

The Jetson path reuses everything already built — the same `shrinkwrap_s1c_simplified.onnx`
file, the same benchmark protocol. Only the last-mile toolkit changes: NVIDIA's
**TensorRT** instead of Intel's OpenVINO.

The important technical point is that a TensorRT engine is **not portable** — it
is compiled for one specific GPU and one TensorRT version, so it must be built
*on the Jetson itself*, not beforehand. The ONNX is portable; the compiled
engine is not. This is why the Jetson scripts (`jetson/build_engines.sh` and
`jetson/trt_benchmark.py`) are designed to run on the device.

When the device is available, the steps are:

1. Copy the ONNX and the `jetson/` kit onto the Jetson.
2. Run `build_engines.sh` to compile FP16 and INT8 engines with `trtexec`.
3. Run `trt_benchmark.py` to score each — the same size / p50 / p95 / accuracy
   columns as every other stage, written to `scoreboard_edge.csv`.

Two practical notes carry over from the research already done. If the board is a
current-generation Orin, full INT8 is available; if it is an original Nano, only
FP16 is (it has no INT8 tensor cores), so FP16 would be the target there. And as
with Intel, the S2 CPU-INT8 model does not transfer — TensorRT re-quantises the
FP32 ONNX for the Jetson's own GPU. The concept transfers, the artifact does not.

### 2. The closing comparison

Once the Jetson numbers exist, the strongest finish is to place the Intel-CPU and
Jetson-GPU results side by side: the same model, the same protocol, two different
edge architectures. That comparison — how the same optimised model behaves on an
Intel laptop versus an NVIDIA embedded GPU — is a genuinely publishable-quality
result for a student project and the natural capstone.

### 3. Optional extensions

If time allows beyond the Jetson, two stages would round the project out: wrapping
the model in a small inference server (FastAPI + Docker) to demonstrate the
serving side, and pushing a live demo to a free host. Neither is required to
answer the original question — the compression-and-deployment story is already
complete — but both would strengthen the "checkpoint to endpoint" framing.

---

## Where things stand, in one line

The model has been shrunk and deployed from cloud to Intel edge silicon with
measured numbers at every step; the Jetson deployment is fully prepared and
waiting only on hardware.
