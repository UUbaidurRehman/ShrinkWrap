#!/usr/bin/env python3
"""
ShrinkWrap - OpenVINO convert + INT8 quantize   [RUN ON THE INTEL LAPTOP]
=========================================================================

Turns the portable ONNX (from Notebook D) into Intel-native models:

  1. OpenVINO IR, FP32   - the reference
  2. OpenVINO IR, FP16   - the safe edge win (near-lossless, always works)
  3. OpenVINO IR, INT8   - fastest, quantised on-device by NNCF using
                           Imagenette calibration images

This is the Intel equivalent of build_engines.sh on the Jetson. Unlike a
TensorRT engine, OpenVINO IR is fairly portable across Intel hardware, but
it's still cleanest to convert on the machine you'll run on.

WHY WE START FROM ONNX, NOT THE S2 .pt
--------------------------------------
The S2 INT8 model was built for x86 fbgemm CPU kernels - a different INT8
than OpenVINO's. So we hand OpenVINO the *pruned FP32* ONNX and let NNCF
re-quantise for Intel. Same rule as the Jetson: the concept transfers, the
artifact does not.

SETUP (once, on the laptop):
    python -m pip install --upgrade openvino nncf onnx torch torchvision pillow numpy
    python -m pip install "networkx<3.5"    # NNCF needs networkx < 3.5 for INT8

USAGE:
    python convert_and_quantize.py --onnx shrinkwrap_s1c_simplified.onnx --data val/

Outputs (into ./ov_models/):  r18_fp32.xml/.bin  r18_fp16.xml/.bin  r18_int8.xml/.bin
"""
import argparse
from pathlib import Path
import numpy as np

import openvino as ov

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((256, 256))
    a = (np.asarray(img, np.float32) / 255.0)[16:240, 16:240]      # centre crop 224
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def list_images(data_dir, limit):
    files = [f for f in Path(data_dir).rglob("*")
             if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    files.sort()
    return files[:limit] if limit else files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="ONNX from Notebook D")
    ap.add_argument("--data", help="ImageFolder val dir for INT8 calibration (needed for INT8)")
    ap.add_argument("--calib", type=int, default=300, help="calibration images")
    ap.add_argument("--outdir", default="ov_models")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    print(f"OpenVINO {ov.__version__}")

    # ---- 1. ONNX -> OpenVINO IR (FP32) ------------------------------------
    model = ov.convert_model(args.onnx)
    ov.save_model(model, out / "r18_fp32.xml", compress_to_fp16=False)
    print(f"saved  {out/'r18_fp32.xml'}")

    # ---- 2. FP16 IR (weights compressed; near-lossless, big edge win) -----
    ov.save_model(model, out / "r18_fp16.xml", compress_to_fp16=True)
    print(f"saved  {out/'r18_fp16.xml'}   (FP16 weights)")

    # ---- 3. INT8 via NNCF post-training quantization ----------------------
    if not args.data:
        print("\n(no --data given) skipping INT8. Re-run with --data val/ to build INT8.")
        return

    import nncf   # imported here so FP32/FP16 work even without nncf installed

    files = list_images(args.data, args.calib)
    if not files:
        print(f"no images under {args.data}; skipping INT8")
        return
    print(f"calibrating INT8 on {len(files)} images...")

    # NNCF feeds calibration data through the model to pick per-tensor scales.
    # transform_fn maps each raw item to exactly what the model input expects.
    def transform_fn(path):
        return preprocess(path)

    calibration_dataset = nncf.Dataset(files, transform_fn)
    try:
        int8_model = nncf.quantize(model, calibration_dataset)    # the whole INT8 step
    except TypeError as e:
        # Known NNCF<->networkx version clash: newer networkx rejects the
        # positional args NNCF passes to DiGraph. FP32/FP16 above are fine.
        print(f"\n! INT8 step failed ({e}).")
        print("  This is an NNCF/networkx version mismatch, not a model problem.")
        print("  Fix:  python -m pip install \"networkx<3.5\"   (or: pip install -U nncf)")
        print("  FP32 and FP16 IR were saved successfully - re-run for INT8 after the fix.")
        return
    ov.save_model(int8_model, out / "r18_int8.xml", compress_to_fp16=False)
    print(f"saved  {out/'r18_int8.xml'}   (INT8, NNCF-calibrated)")

    print("""
Done. Next - benchmark each on your Intel hardware:
  python ov_benchmark.py --model ov_models/r18_fp32.xml --device CPU --tag EDGE-ov-fp32 --data val/
  python ov_benchmark.py --model ov_models/r18_fp16.xml --device CPU --tag EDGE-ov-fp16 --data val/
  python ov_benchmark.py --model ov_models/r18_int8.xml --device CPU --tag EDGE-ov-int8 --data val/
  # swap --device GPU for the Intel iGPU, or NPU on Core Ultra chips
""")


if __name__ == "__main__":
    main()
