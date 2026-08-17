#!/usr/bin/env python3
"""
ShrinkWrap - OpenVINO on-device benchmark   [RUN ON THE INTEL LAPTOP]
=====================================================================

Scores an OpenVINO IR model the same way benchmark.py scores everything else:
size, latency p50/p95, top-1 accuracy. Intel equivalent of trt_benchmark.py.

THE PROTOCOL IS IDENTICAL to every other stage - batch 1, 20 warm-up,
100 timed iterations, median + p95 - so Intel edge numbers slot straight into
the scoreboard next to S0/S1/S2. Keeping the protocol constant is the point.

SETUP:  python -m pip install openvino pillow numpy

USAGE:
  python ov_benchmark.py --model ov_models/r18_int8.xml --device CPU --tag EDGE-ov-int8 --data val/
  # --device CPU | GPU (Intel iGPU) | NPU (Core Ultra)
"""
import argparse, csv, statistics, time
from pathlib import Path
import numpy as np
import openvino as ov

WARMUP, TIMED = 20, 100
SCOREBOARD = "scoreboard_edge_intel.csv"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((256, 256))
    a = (np.asarray(img, np.float32) / 255.0)[16:240, 16:240]
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def ir_size_mb(xml_path):
    # an IR is two files: .xml (graph) + .bin (weights). Count both.
    xml = Path(xml_path)
    bin_ = xml.with_suffix(".bin")
    total = xml.stat().st_size + (bin_.stat().st_size if bin_.exists() else 0)
    return total / 1e6


def latency(compiled, in_port):
    x = np.random.rand(1, 3, 224, 224).astype(np.float32)
    req = compiled.create_infer_request()
    for _ in range(WARMUP):
        req.infer({in_port: x})
    s = []
    for _ in range(TIMED):
        t0 = time.perf_counter()
        req.infer({in_port: x})
        s.append((time.perf_counter() - t0) * 1000)
    s.sort()
    return statistics.median(s), s[int(0.95 * len(s)) - 1]


def accuracy(compiled, in_port, out_port, data_dir, limit=None):
    classes = sorted(d.name for d in Path(data_dir).iterdir() if d.is_dir())
    files = [(f, i) for i, c in enumerate(classes)
             for f in sorted((Path(data_dir) / c).glob("*"))
             if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if limit:
        files = files[:limit]
    req = compiled.create_infer_request()
    correct = 0
    for n, (f, y) in enumerate(files, 1):
        out = req.infer({in_port: preprocess(f)})[out_port]
        correct += int(int(out.argmax()) == y)
        if n % 200 == 0:
            print(f"  ...{n}/{len(files)}  running {100*correct/n:.2f}%", end="\r")
    print(" " * 40, end="\r")
    return 100.0 * correct / len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="OpenVINO IR .xml")
    ap.add_argument("--device", default="CPU", help="CPU | GPU | NPU")
    ap.add_argument("--tag", default="EDGE-ov")
    ap.add_argument("--data", help="ImageFolder val dir for accuracy (optional)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    core = ov.Core()
    print(f"OpenVINO {ov.__version__}")
    model = core.read_model(args.model)

    # Compile directly on the requested device. We deliberately do NOT call
    # core.available_devices: on Windows that probes every plugin, including
    # the Intel GPU plugin, which pops a loader error if the GPU driver's
    # OpenCL runtime is outdated. Asking for CPU loads only the CPU plugin,
    # so no GPU probe and no popup. Only touch the GPU when you explicitly
    # request --device GPU (and have updated the Intel graphics driver).
    try:
        compiled = core.compile_model(model, args.device, {"PERFORMANCE_HINT": "LATENCY"})
    except Exception as e:
        print(f"! could not use {args.device} ({e}); falling back to CPU")
        args.device = "CPU"
        compiled = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    in_port = compiled.inputs[0]
    out_port = compiled.outputs[0]

    size_mb = ir_size_mb(args.model)
    p50, p95 = latency(compiled, in_port)
    top1 = accuracy(compiled, in_port, out_port, args.data, args.limit) if args.data else ""

    print(f"\n=== {args.tag}  [{Path(args.model).name} on {args.device}] ===")
    print(f"  IR size      {size_mb:.2f} MB (.xml + .bin)")
    print(f"  latency      p50 {p50:.2f} ms | p95 {p95:.2f} ms  (batch 1, {TIMED} runs)")
    if top1 != "":
        print(f"  top-1        {top1:.2f}%")

    row = dict(tag=args.tag, device=args.device, model=Path(args.model).name,
               size_mb=round(size_mb, 3), lat_p50_ms=round(p50, 3), lat_p95_ms=round(p95, 3),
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
