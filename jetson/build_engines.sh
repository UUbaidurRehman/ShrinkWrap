#!/usr/bin/env bash
# ShrinkWrap - build TensorRT engines on the Jetson   [RUN ON DEVICE]
# ============================================================================
# A TensorRT engine is compiled for ONE GPU + ONE TensorRT version. It is NOT
# portable - you cannot build it on Kaggle and copy it here. That is why this
# script runs on the Jetson, not before. The .onnx is portable; the .engine is
# not.
#
# Prereqs (already on a JetPack image): trtexec at /usr/src/tensorrt/bin/trtexec
# Input: shrinkwrap_s1c_simplified.onnx  (from Notebook D)
#
# Usage:  bash build_engines.sh shrinkwrap_s1c_simplified.onnx
set -euo pipefail

ONNX="${1:-shrinkwrap_s1c_simplified.onnx}"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
LOG=engine_build.log
: > "$LOG"

echo "== ShrinkWrap engine build =="
"$TRTEXEC" --version 2>&1 | head -1 | tee -a "$LOG"
echo "ONNX: $ONNX" | tee -a "$LOG"

# ---------------------------------------------------------------------------
# 1. FP32 baseline engine - the reference point on THIS hardware.
#    (Every latency number is only meaningful next to another from the same box.)
echo -e "\n[1/3] FP32 baseline engine ..." | tee -a "$LOG"
"$TRTEXEC" --onnx="$ONNX" --saveEngine=r18_fp32.engine \
  --noDataTransfers --useCudaGraph --avgRuns=200 2>&1 | tee -a "$LOG" | grep -iE "latency|throughput|mean" || true

# ---------------------------------------------------------------------------
# 2. FP16 engine - the realistic edge win. Near-lossless, big speedup, and it
#    works on EVERY Jetson (including the old Nano). No calibration needed.
echo -e "\n[2/3] FP16 engine ..." | tee -a "$LOG"
"$TRTEXEC" --onnx="$ONNX" --fp16 --saveEngine=r18_fp16.engine \
  --noDataTransfers --useCudaGraph --avgRuns=200 2>&1 | tee -a "$LOG" | grep -iE "latency|throughput|mean" || true

# ---------------------------------------------------------------------------
# 3. INT8 engine - fastest, but needs calibration for accuracy.
#    QUICK PATH (below): trtexec picks scales with no calibration data -> FAST
#    but accuracy is unreliable. Good for a LATENCY number, not an accuracy one.
#    ACCURATE PATH: build an explicit-QDQ ONNX off-device (calibrate on
#    Imagenette) and feed THAT here - see README_jetson.md. On Orin/Xavier INT8
#    is supported; the original Nano has no INT8 tensor cores, so skip step 3.
echo -e "\n[3/3] INT8 engine (latency only - see README for accurate INT8) ..." | tee -a "$LOG"
"$TRTEXEC" --onnx="$ONNX" --int8 --saveEngine=r18_int8.engine \
  --noDataTransfers --useCudaGraph --avgRuns=200 2>&1 | tee -a "$LOG" | grep -iE "latency|throughput|mean" || true

echo -e "\nDone. Engines: r18_fp32/fp16/int8.engine   Full log: $LOG"
echo "Next: python3 trt_benchmark.py --engine r18_fp16.engine --data <val_dir>"
