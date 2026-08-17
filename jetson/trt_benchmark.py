#!/usr/bin/env python3
"""
ShrinkWrap - TensorRT on-device benchmark   [RUN ON THE JETSON]
================================================================

Scores a built TensorRT engine the same way benchmark.py scores everything
else: size, latency p50/p95, and (optionally) top-1 accuracy. This is what
turns the edge stage from "should be faster" into a measured scoreboard row.

Why a separate script from benchmark.py: TensorRT engines run through the
TensorRT + CUDA runtime, not PyTorch, so the plumbing is different - but the
MEASUREMENT PROTOCOL is identical (batch 1, 20 warm-up, 100 timed, p50/p95).
Keeping the protocol constant is the whole point of the project.

Deps (already on a JetPack image): tensorrt, cuda-python, numpy, pillow.

Usage:
  python3 trt_benchmark.py --engine r18_fp16.engine --tag EDGE-fp16
  python3 trt_benchmark.py --engine r18_int8.engine --tag EDGE-int8 --data val/
"""
import argparse, csv, gzip, os, statistics, time
from pathlib import Path
import numpy as np

import tensorrt as trt
from cuda import cudart   # cuda-python; ships with JetPack

WARMUP, TIMED = 20, 100
SCOREBOARD = "scoreboard_edge.csv"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _check(err):
    if isinstance(err, tuple):
        code, *rest = err
        if int(code) != 0:
            raise RuntimeError(f"CUDA error {code}")
        return rest[0] if len(rest) == 1 else rest
    return err


class Engine:
    """Minimal TensorRT runner: load engine, bind buffers, infer."""

    def __init__(self, path):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.path = path

        # assume single input / single output (true for ResNet-18 classifier)
        self.i_name = [n for n in self.engine if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.o_name = [n for n in self.engine if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        self.ctx.set_input_shape(self.i_name, (1, 3, 224, 224))

        self.i_shape = tuple(self.ctx.get_tensor_shape(self.i_name))
        self.o_shape = tuple(self.ctx.get_tensor_shape(self.o_name))
        self.h_in = np.ascontiguousarray(np.zeros(self.i_shape, np.float32))
        self.h_out = np.ascontiguousarray(np.zeros(self.o_shape, np.float32))
        self.d_in = _check(cudart.cudaMalloc(self.h_in.nbytes))
        self.d_out = _check(cudart.cudaMalloc(self.h_out.nbytes))
        self.stream = _check(cudart.cudaStreamCreate())
        self.ctx.set_tensor_address(self.i_name, int(self.d_in))
        self.ctx.set_tensor_address(self.o_name, int(self.d_out))

    def infer(self, x):
        self.h_in[...] = x
        _check(cudart.cudaMemcpyAsync(self.d_in, self.h_in.ctypes.data, self.h_in.nbytes,
               cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        self.ctx.execute_async_v3(self.stream)
        _check(cudart.cudaMemcpyAsync(self.h_out.ctypes.data, self.d_out, self.h_out.nbytes,
               cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        _check(cudart.cudaStreamSynchronize(self.stream))
        return self.h_out.copy()


def latency(eng):
    x = np.random.rand(*eng.i_shape).astype(np.float32)
    for _ in range(WARMUP):
        eng.infer(x)
    s = []
    for _ in range(TIMED):
        t0 = time.perf_counter(); eng.infer(x); s.append((time.perf_counter() - t0) * 1000)
    s.sort()
    return statistics.median(s), s[int(0.95 * len(s)) - 1]


def preprocess(path):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((256, 256))
    a = (np.asarray(img, np.float32) / 255.0)[16:240, 16:240]
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def accuracy(eng, data_dir, limit=None):
    classes = sorted(d.name for d in Path(data_dir).iterdir() if d.is_dir())
    files = [(f, i) for i, c in enumerate(classes)
             for f in sorted((Path(data_dir) / c).glob("*")) if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if limit:
        files = files[:limit]
    correct = 0
    for f, y in files:
        if int(eng.infer(preprocess(f)).argmax()) == y:
            correct += 1
    return 100.0 * correct / len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tag", default="EDGE")
    ap.add_argument("--data", help="ImageFolder val dir for accuracy (optional)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    eng = Engine(args.engine)
    size_mb = os.path.getsize(args.engine) / 1e6
    p50, p95 = latency(eng)
    top1 = accuracy(eng, args.data, args.limit) if args.data else ""

    print(f"\n=== {args.tag}  [{args.engine}] ===")
    print(f"  engine size  {size_mb:.2f} MB")
    print(f"  latency      p50 {p50:.2f} ms | p95 {p95:.2f} ms  (batch 1, {TIMED} runs)")
    if top1 != "":
        print(f"  top-1        {top1:.2f}%")

    row = dict(tag=args.tag, engine=args.engine, size_mb=round(size_mb, 3),
               lat_p50_ms=round(p50, 3), lat_p95_ms=round(p95, 3),
               top1=round(top1, 2) if top1 != "" else "")
    exists = Path(SCOREBOARD).exists()
    with open(SCOREBOARD, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)
    print(f"  -> {SCOREBOARD}")


if __name__ == "__main__":
    main()
