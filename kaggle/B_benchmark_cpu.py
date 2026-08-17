# ShrinkWrap - Notebook B: benchmark + first INT8 win  [RUN ON KAGGLE **CPU**]
# ============================================================================
# This is your week-1 demo. It produces scoreboard rows S0 and S2.
#
# BEFORE YOU RUN - in the Kaggle right-hand sidebar:
#   Accelerator .... None  (CPU)   <-- IMPORTANT: GPU here would be wrong AND
#                                      would burn your 30 hr/week quota for
#                                      nothing. We deploy to CPU, so we
#                                      measure on CPU.
#   Internet ....... ON
#
# INPUT: s0_baseline.pt from Notebook A. Two ways to get it in:
#   (a) Kaggle > Add Data > Upload > create a dataset from the .pt file, then
#       point CKPT at /kaggle/input/<your-dataset>/s0_baseline.pt
#   (b) Notebook > File > Add notebook output (from Notebook A)
#
# OUTPUT: scoreboard.csv with two real rows in it.
#
# WHY CPU MEASUREMENT IS THE POINT
#   A latency number is only meaningful next to another number taken the same
#   way. Fix the machine, the thread count, and the batch size, and never
#   change them again for the rest of the project.

# %% -------------------------------------------------------------------------
# 1. Setup - the measurement protocol, fixed for the whole project
import csv, gzip, io, os, statistics, time
from pathlib import Path
import torch, torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

THREADS = 4        # pinned. never change this mid-project.
WARMUP = 20        # discarded iterations
TIMED = 100        # measured iterations
BATCH_INFER = 1    # a real endpoint serves one request at a time
SCOREBOARD = "/kaggle/working/scoreboard.csv"

torch.set_num_threads(THREADS)
torch.set_grad_enabled(False)
print(f"torch {torch.__version__} | CPU threads pinned to {THREADS}")
print(f"cores available: {os.cpu_count()}")

CKPT = "/kaggle/input/shrinkwrap/s0_baseline.pt"   # <-- EDIT THIS PATH
DATA_ROOT = "/kaggle/working/data"

# %% -------------------------------------------------------------------------
# 2. Validation data - identical transform to Notebook A. Non-negotiable.
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

try:
    val_ds = torchvision.datasets.Imagenette(DATA_ROOT, split="val", size="320px",
                                             download=True, transform=val_tf)
except RuntimeError:
    val_ds = torchvision.datasets.Imagenette(DATA_ROOT, split="val", size="320px",
                                             download=False, transform=val_tf)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
N_CLASSES = len(val_ds.classes)
print(f"val images: {len(val_ds)} | classes: {N_CLASSES}")

# a small fixed calibration set for quantisation (never from the val set in
# real work - but with Imagenette's tiny val split this is acceptable for a
# week-1 demo. Note it in the report.)
calib_dl = DataLoader(torch.utils.data.Subset(val_ds, range(0, 256)), batch_size=32)


# %% -------------------------------------------------------------------------
# 3. Measurement functions - the same protocol as benchmark.py
def size_of(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    raw = buf.getvalue()
    return len(raw) / 1e6, len(gzip.compress(raw)) / 1e6


def params_of(model):
    """Walk modules, not the state_dict.

    A quantised Conv2d keeps its weights inside _packed_params - they are not
    float tensors, so scanning state_dict for floating-point entries silently
    skips them and reports nonsense (the first version of this notebook said
    an INT8 ResNet-18 had 4,830 parameters; it has 11,181,642). Walking
    modules also correctly excludes BatchNorm running_mean/running_var, which
    are buffers rather than parameters.
    """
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
        if callable(v):                      # quantised modules use .weight()
            try:
                return v()
            except Exception:
                return None
        return v

    for mod in model.modules():
        if list(mod.children()):             # containers, skip to avoid double count
            continue
        tally(fetch(mod, "weight"))
        tally(fetch(mod, "bias"))
    return total, nonzero


def latency_of(model):
    x = torch.randn(BATCH_INFER, 3, 224, 224)
    for _ in range(WARMUP):
        model(x)
    s = []
    for _ in range(TIMED):
        t0 = time.perf_counter()
        model(x)
        s.append((time.perf_counter() - t0) * 1000)
    s.sort()
    return statistics.median(s), s[int(0.95 * len(s)) - 1]


def accuracy_of(model):
    correct = total = 0
    for x, y in val_dl:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
        print(f"  ...{total}/{len(val_ds)}", end="\r")
    return 100.0 * correct / total


def score(tag, model, baseline_top1=None):
    print(f"\n=== {tag} ===")
    model.eval()
    mb, gz = size_of(model)
    tot, nz = params_of(model)
    p50, p95 = latency_of(model)
    top1 = accuracy_of(model)
    ret = round(100 * top1 / baseline_top1, 2) if baseline_top1 else 100.0
    bpp = mb * 1e6 / tot

    print(f"  size      {mb:.2f} MB raw | {gz:.2f} MB gzipped")
    print(f"  params    {tot:,} ({100*(1-nz/tot):.1f}% sparse)")
    print(f"  density   {bpp:.2f} bytes/param")
    print(f"  latency   p50 {p50:.2f} ms | p95 {p95:.2f} ms  (tail {p95/p50:.2f}x p50)")
    print(f"  top-1     {top1:.2f}%   retention {ret:.2f}%")

    row = dict(tag=tag, backend="pytorch", size_mb=round(mb, 3), size_gz_mb=round(gz, 3),
               params=tot, params_nonzero=nz, sparsity_pct=round(100 * (1 - nz / tot), 2),
               bytes_per_param=round(bpp, 3),
               lat_p50_ms=round(p50, 3), lat_p95_ms=round(p95, 3),
               top1=round(top1, 2), retention=ret)
    exists = Path(SCOREBOARD).exists()
    with open(SCOREBOARD, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)
    return top1, p50, mb


# %% -------------------------------------------------------------------------
# 4. S0 - the FP32 baseline
sd = torch.load(CKPT, map_location="cpu")
m0 = torchvision.models.resnet18(weights=None, num_classes=N_CLASSES)
m0.load_state_dict(sd)
m0.eval()
top1_0, p50_0, mb_0 = score("S0-baseline", m0)

# %% -------------------------------------------------------------------------
# 5. S2 - static post-training INT8 quantisation
#
# Using torchvision's *quantizable* ResNet-18: same layer names as the plain
# one, so the checkpoint loads straight in, but it carries the QuantStub /
# DeQuantStub and a fuse_model() that folds Conv+BN+ReLU into single ops.
#
# API NOTE: torch.ao.quantization is deprecated - PyTorch has moved to torchao
# and plans to remove this in 2.10. It is used here because it is still the
# shortest working path to INT8 CNNs today. Week 4 is where you evaluate
# torchao properly and compare. Say this out loud in the demo; knowing an API
# is deprecated and choosing it deliberately is a different thing from not
# knowing.
from torchvision.models.quantization import resnet18 as qresnet18

mq = qresnet18(weights=None, num_classes=N_CLASSES, quantize=False)
mq.load_state_dict(sd)
mq.eval()

mq.fuse_model(is_qat=False)                                    # graph reduction, in miniature
mq.qconfig = torch.ao.quantization.get_default_qconfig("x86")
torch.ao.quantization.prepare(mq, inplace=True)

print("calibrating on 256 images...")
for x, _ in calib_dl:                                          # observers watch activation ranges
    mq(x)

torch.ao.quantization.convert(mq, inplace=True)
print("converted to INT8")

top1_2, p50_2, mb_2 = score("S2-quantised-int8", mq, baseline_top1=top1_0)

# %% -------------------------------------------------------------------------
# 6. The week-1 result
print(f"""
=========================== WEEK 1 RESULT ===========================
  size      {mb_0:6.2f} MB  ->  {mb_2:6.2f} MB      ({mb_0/mb_2:.2f}x smaller)
  latency   {p50_0:6.2f} ms  ->  {p50_2:6.2f} ms      ({p50_0/p50_2:.2f}x faster)
  top-1     {top1_0:6.2f} %   ->  {top1_2:6.2f} %       ({top1_2-top1_0:+.2f} points)
=====================================================================
Two rows of the scoreboard, measured under one protocol. That is the demo.
scoreboard.csv is in the Output tab.
""")

with open(SCOREBOARD) as f:
    print(f.read())
