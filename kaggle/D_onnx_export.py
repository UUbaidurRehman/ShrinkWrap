# ShrinkWrap - Notebook D: ONNX export + graph reduction (S3)   [Kaggle CPU or GPU]
# ============================================================================
# This is stage S3 AND the bridge to the edge device. It does two jobs:
#
#   1. Graph reduction  - export to ONNX, simplify, fuse. Measured as S3.
#   2. Edge hand-off     - the .onnx file is what the Jetson consumes. TensorRT
#                          on the device re-quantises it for the GPU.
#
# WHY WE EXPORT THE PRUNED FP32 MODEL, NOT THE S2 INT8 MODEL
# ----------------------------------------------------------
# The S2 model was quantised for x86 CPU kernels (fbgemm). That INT8 does NOT
# transfer to a Jetson GPU. For the edge, you export the *pruned FP32* model
# (S1c) to ONNX and let TensorRT quantise on the device, for its own hardware.
# So the edge pipeline is:   S1c (pruned FP32) -> ONNX (here) -> TensorRT (Jetson)
#
# Internet ON. Runs in ~1 min. No GPU required.
# INPUT: s1_pruned.pth (whole-model object from Notebook C) - add via Kaggle
#        Add Data, then fix PRUNED below. Falls back to a fresh model if absent.

# %% ------------------------------------------------------------------------
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxslim"], check=True)

import copy
import numpy as np
import onnx, onnxruntime as ort
import torch, torchvision

N_CLASSES = 10
PRUNED = "/kaggle/input/shrinkwrap/s1_pruned.pth"   # <-- EDIT (whole-model .pth from Notebook C)
OUT_RAW = "/kaggle/working/shrinkwrap_s1c.onnx"
OUT_OPT = "/kaggle/working/shrinkwrap_s1c_simplified.onnx"
OPSET = 17
print(f"torch {torch.__version__} | onnx {onnx.__version__} | ort {ort.__version__}")


# %% ------------------------------------------------------------------------
# 1. Load the model to export. Prefer the pruned S1c; fall back to plain R18.
def load_model():
    try:
        m = torch.load(PRUNED, map_location="cpu", weights_only=False)
        print("loaded pruned S1c model")
    except Exception as e:
        print(f"(pruned model not found: {e}) -> using a fresh ResNet-18 for the demo")
        m = torchvision.models.resnet18(weights=None, num_classes=N_CLASSES)
    return m.eval()


model = load_model()
example = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    torch_out = model(example).numpy()
print("torch output shape:", torch_out.shape)

# %% ------------------------------------------------------------------------
# 2. Export to ONNX.
#    dynamic batch axis so the same graph serves batch 1 (latency) or N (throughput).
torch.onnx.export(
    model, example, OUT_RAW,
    input_names=["input"], output_names=["logits"],
    opset_version=OPSET,
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
)
onnx.checker.check_model(onnx.load(OUT_RAW))
raw_nodes = len(onnx.load(OUT_RAW).graph.node)
print(f"exported: {OUT_RAW}  ({raw_nodes} nodes)")

# %% ------------------------------------------------------------------------
# 3. Graph reduction: simplify + fuse.
#    onnxslim folds constants, removes dead nodes, and fuses patterns like
#    Conv+BatchNorm into a single Conv - the "graph reduction" of stage S3.
#    (Conv+BN folding is why the node count drops: BN becomes part of the Conv.)
subprocess.run([sys.executable, "-m", "onnxslim", OUT_RAW, OUT_OPT], check=True)
opt_nodes = len(onnx.load(OUT_OPT).graph.node)
print(f"simplified: {OUT_OPT}  ({opt_nodes} nodes)")
print(f"graph reduction: {raw_nodes} -> {opt_nodes} nodes  ({raw_nodes - opt_nodes} fused/folded away)")

# %% ------------------------------------------------------------------------
# 4. Correctness: the optimised ONNX must still match PyTorch.
#    A faster graph that changed the answer is not a win.
sess = ort.InferenceSession(OUT_OPT, providers=["CPUExecutionProvider"])
onnx_out = sess.run(None, {"input": example.numpy()})[0]
max_abs_diff = float(np.max(np.abs(torch_out - onnx_out)))
agree = int((torch_out.argmax(1) == onnx_out.argmax(1)).all())
print(f"max |torch - onnx| = {max_abs_diff:.2e}   prediction agrees: {bool(agree)}")
assert max_abs_diff < 1e-3, "ONNX output drifted from PyTorch - investigate before trusting it"

# %% ------------------------------------------------------------------------
# 5. What to carry to the Jetson.
print(f"""
================= S3 DONE - ready for the edge =================
  graph: {raw_nodes} -> {opt_nodes} nodes (Conv+BN folded)
  numerics: matches PyTorch to {max_abs_diff:.1e}

  Download from Output tab:
    {OUT_OPT.split('/')[-1]}   <- this goes to the Jetson

  On the device (see jetson/README_jetson.md):
    trtexec --onnx=shrinkwrap_s1c_simplified.onnx --fp16  --saveEngine=r18_fp16.engine
    trtexec --onnx=shrinkwrap_s1c_simplified.onnx --int8  --saveEngine=r18_int8.engine
  TensorRT quantises for the Jetson GPU - the x86 S2 INT8 model is not used here.
===============================================================
""")
