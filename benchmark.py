"""
ShrinkWrap - benchmark harness
==============================

The single measurement tool for the whole project. Every model variant
(baseline, pruned, quantised, ONNX, ...) is scored by this same script so
that every number in the final report is comparable.

Build this FIRST, before any optimisation work. A speedup you cannot
measure under a fixed protocol is not a result.

What it reports per model
-------------------------
  size_mb          raw serialised size on disk
  size_gz_mb       gzip-compressed size  <-- where unstructured pruning shows up
  params           total parameters
  params_nonzero   non-zero parameters   <-- sparsity check
  bytes_per_param  size_mb / params      <-- separates quantisation from pruning
  lat_p50_ms       median single-image latency
  lat_p95_ms       95th percentile latency
  top1             top-1 accuracy (%)
  retention        top1 / baseline_top1 * 100

Why bytes_per_param earns its column
------------------------------------
Quantisation and pruning both shrink a file, but they do completely different
things, and one number tells them apart:

  quantisation  keeps every parameter, stores each in fewer bytes
                -> params unchanged, bytes_per_param falls (4.0 -> 1.0)
  pruning       removes parameters, each survivor still costs the same
                -> params (or params_nonzero) falls, bytes_per_param unchanged

If you only look at file size you cannot tell which one you did.

Measurement protocol (do not change mid-project)
------------------------------------------------
  * CPU only, thread count pinned (--threads)
  * batch size 1 (a real endpoint serves one request at a time)
  * 20 warm-up iterations discarded, then 100 timed iterations
  * median and p95 reported, never the mean (outliers wreck the mean)
  * every variant measured on the same machine, same session where possible

Usage
-----
  # 1. Verify the harness works (random data, no dataset needed):
  python benchmark.py --demo

  # 2. Score a real checkpoint:
  python benchmark.py --torch runs/s0_baseline.pt --data data/imagenette/val --tag S0-baseline

  # 3. Score an exported ONNX model:
  python benchmark.py --onnx runs/s3_optimised.onnx --data data/imagenette/val --tag S3-graph

Results append to scoreboard.csv. That CSV is the project's core artifact.

Author: Ubaid ur Rehman
"""

import argparse
import csv
import gzip
import io
import os
import statistics
import time
from pathlib import Path

import numpy as np

SCOREBOARD = "scoreboard.csv"
WARMUP = 20
TIMED = 100
INPUT_SHAPE = (1, 3, 224, 224)  # ResNet-18 / Imagenette

FIELDS = [
    "tag", "backend", "size_mb", "size_gz_mb", "params", "params_nonzero",
    "sparsity_pct", "bytes_per_param", "lat_p50_ms", "lat_p95_ms",
    "top1", "retention",
]


# --------------------------------------------------------------------------
# Runners: one thin wrapper per backend, so the harness itself stays backend
# agnostic. Add a new backend by adding a class with .predict() and .size().
# --------------------------------------------------------------------------

class TorchRunner:
    backend = "pytorch"

    def __init__(self, checkpoint, threads):
        import torch
        import torchvision

        torch.set_num_threads(threads)
        torch.set_grad_enabled(False)
        self.torch = torch

        obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):  # a state_dict was saved
            model = torchvision.models.resnet18(weights=None, num_classes=10)
            model.load_state_dict(obj)
        else:                      # a whole model was saved (quantised models need this)
            model = obj
        self.model = model.eval()

    def predict(self, x):
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(x)).numpy()

    def size(self):
        buf = io.BytesIO()
        self.torch.save(self.model.state_dict(), buf)
        raw = buf.getvalue()
        return len(raw), len(gzip.compress(raw))

    def param_counts(self):
        """Total and non-zero parameters.

        Walks modules rather than the state_dict, because a quantised Conv2d
        or Linear keeps its weights inside _packed_params - they are not
        float tensors, so a naive state_dict scan silently skips them and
        reports a nonsense count (this bit me: an INT8 ResNet-18 came back
        as '4,830 parameters'). Module walking also correctly excludes
        BatchNorm running_mean/running_var, which are buffers, not
        parameters.
        """
        torch = self.torch
        total = nonzero = 0

        def tally(t):
            nonlocal total, nonzero
            if t is None or not torch.is_tensor(t):
                return
            if t.is_quantized:
                t = t.int_repr()
            total += t.numel()
            nonzero += int((t != 0).sum())

        def fetch(mod, attr):
            v = getattr(mod, attr, None)
            if callable(v):          # quantised modules expose .weight() / .bias()
                try:
                    return v()
                except Exception:
                    return None
            return v

        for mod in self.model.modules():
            if list(mod.children()):     # containers only, avoid double counting
                continue
            tally(fetch(mod, "weight"))
            tally(fetch(mod, "bias"))
        return total, nonzero


class OnnxRunner:
    backend = "onnxruntime"

    def __init__(self, path, threads):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # ORT_ENABLE_ALL applies every graph optimisation: constant folding,
        # dead-node elimination, Conv+BatchNorm folding, MatMul+Add fusion.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.path = path
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

        import onnx
        self.node_count = len(onnx.load(path).graph.node)
        print(f"  ONNX graph nodes: {self.node_count}")

    def predict(self, x):
        return self.sess.run(None, {self.input_name: x})[0]

    def size(self):
        raw = Path(self.path).read_bytes()
        return len(raw), len(gzip.compress(raw))

    def param_counts(self):
        import onnx
        from onnx import numpy_helper
        total = nonzero = 0
        for init in onnx.load(self.path).graph.initializer:
            arr = numpy_helper.to_array(init)
            total += arr.size
            nonzero += int(np.count_nonzero(arr))
        return total, nonzero


class DemoRunner:
    """Fake model. Lets you prove the harness works before any real training."""
    backend = "demo"

    def __init__(self, threads):
        rng = np.random.default_rng(0)
        self.w = rng.standard_normal((int(np.prod(INPUT_SHAPE[1:])), 10)).astype(np.float32)

    def predict(self, x):
        return x.reshape(x.shape[0], -1) @ self.w

    def size(self):
        raw = self.w.tobytes()
        return len(raw), len(gzip.compress(raw))

    def param_counts(self):
        return self.w.size, int(np.count_nonzero(self.w))


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

def measure_latency(runner, verbose=True):
    """Warm up, then time TIMED single-image forward passes. Returns p50, p95 in ms."""
    x = np.random.rand(*INPUT_SHAPE).astype(np.float32)

    for _ in range(WARMUP):
        runner.predict(x)

    samples = []
    for _ in range(TIMED):
        t0 = time.perf_counter()
        runner.predict(x)
        samples.append((time.perf_counter() - t0) * 1000.0)

    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[int(0.95 * len(samples)) - 1]
    if verbose:
        print(f"  latency  p50={p50:.2f} ms   p95={p95:.2f} ms   (n={TIMED}, batch=1)")
    return p50, p95


def measure_accuracy(runner, data_dir, limit=None):
    """Top-1 accuracy over an ImageFolder-style directory: data_dir/<class>/*.jpg"""
    if data_dir is None:
        return None

    from PIL import Image

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    classes = sorted(d.name for d in Path(data_dir).iterdir() if d.is_dir())
    files = [(f, i) for i, c in enumerate(classes)
             for f in sorted((Path(data_dir) / c).glob("*"))
             if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if limit:
        rng = np.random.default_rng(0)
        files = [files[i] for i in rng.permutation(len(files))[:limit]]

    correct = 0
    for n, (path, label) in enumerate(files, 1):
        img = Image.open(path).convert("RGB").resize((256, 256))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr[16:240, 16:240]                      # centre crop to 224
        arr = ((arr - mean) / std).transpose(2, 0, 1)  # HWC -> CHW, normalised
        pred = int(runner.predict(arr[None].astype(np.float32)).argmax())
        correct += (pred == label)
        if n % 200 == 0:
            print(f"  ...{n}/{len(files)}  running top-1 {100*correct/n:.2f}%", end="\r")

    top1 = 100.0 * correct / len(files)
    print(f"  accuracy top-1={top1:.2f}%  over {len(files)} images{' ' * 20}")
    return top1


def baseline_top1():
    """Read the S0 row from the scoreboard so retention can be computed."""
    if not Path(SCOREBOARD).exists():
        return None
    with open(SCOREBOARD, newline="") as f:
        for row in csv.DictReader(f):
            if row["tag"].upper().startswith("S0") and row["top1"]:
                return float(row["top1"])
    return None


def append_row(row):
    exists = Path(SCOREBOARD).exists()
    with open(SCOREBOARD, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="ShrinkWrap benchmark harness")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--torch", metavar="CKPT", help="PyTorch checkpoint (.pt)")
    src.add_argument("--onnx", metavar="MODEL", help="ONNX model (.onnx)")
    src.add_argument("--demo", action="store_true", help="fake model, verifies the harness")
    ap.add_argument("--data", help="validation dir (ImageFolder layout); omit to skip accuracy")
    ap.add_argument("--tag", default="untagged", help="scoreboard row label, e.g. S1-pruned")
    ap.add_argument("--threads", type=int, default=4, help="pinned CPU threads (keep constant!)")
    ap.add_argument("--limit", type=int, help="evaluate only N images (quick check)")
    args = ap.parse_args()

    if args.demo:
        runner, tag = DemoRunner(args.threads), args.tag if args.tag != "untagged" else "DEMO"
    elif args.torch:
        runner, tag = TorchRunner(args.torch, args.threads), args.tag
    else:
        runner, tag = OnnxRunner(args.onnx, args.threads), args.tag

    print(f"\n=== {tag}  [{runner.backend}, {args.threads} threads] ===")

    size_b, size_gz_b = runner.size()
    total, nonzero = runner.param_counts()
    sparsity = 100.0 * (1 - nonzero / total) if total else 0.0
    bpp = size_b / total if total else 0.0
    print(f"  size     {size_b/1e6:.2f} MB raw   {size_gz_b/1e6:.2f} MB gzipped")
    print(f"  params   {total:,} total   {nonzero:,} non-zero   ({sparsity:.1f}% sparse)")
    print(f"  density  {bpp:.2f} bytes/param   "
          f"({'fp32-ish' if bpp > 3 else 'int8-ish' if bpp > 0.8 else 'sub-byte'})")

    p50, p95 = measure_latency(runner)
    top1 = measure_accuracy(runner, args.data, args.limit)

    base = baseline_top1()
    retention = round(100.0 * top1 / base, 2) if (top1 and base) else ""
    if retention:
        print(f"  retention {retention}% of baseline top-1")

    append_row({
        "tag": tag, "backend": runner.backend,
        "size_mb": round(size_b / 1e6, 3), "size_gz_mb": round(size_gz_b / 1e6, 3),
        "params": total, "params_nonzero": nonzero, "sparsity_pct": round(sparsity, 2),
        "bytes_per_param": round(bpp, 3),
        "lat_p50_ms": round(p50, 3), "lat_p95_ms": round(p95, 3),
        "top1": round(top1, 2) if top1 else "", "retention": retention,
    })
    print(f"  -> appended to {SCOREBOARD}\n")


if __name__ == "__main__":
    main()
