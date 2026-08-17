# ShrinkWrap - Notebook C: pruning (S1)   [RUN ON KAGGLE **GPU**]
# ============================================================================
# This is the stage your supervisor told you to understand deeply. The whole
# notebook is built to teach the one idea that matters:
#
#     Not all pruning makes a model faster. Only ONE kind does.
#
# It produces THREE scoreboard rows, on purpose, so the difference is a
# measured number in your own table rather than a claim from a slide:
#
#   S1a  unstructured pruning  -> 50% of weights zeroed, model SAME SPEED
#   S1b  structured pruning    -> 30% of channels REMOVED, model FASTER,
#                                 accuracy drops
#   S1c  S1b after fine-tuning -> accuracy recovered, still faster
#
# GPU is needed for the fine-tuning in S1c. Internet ON (installs one library,
# downloads the dataset). Runtime ~15-20 min. Costs ~0.3 hr of GPU quota.
#
# INPUT: s0_baseline.pt  (same checkpoint you fed Notebook B).
#        Add it via Kaggle > Add Data, then fix CKPT below.

# %% ------------------------------------------------------------------------
# 0. Install torch-pruning. torch.nn.utils.prune (built in) can only MASK
#    weights - it cannot remove channels, so it can never make the model
#    faster. Real channel removal on a ResNet needs a library that
#    understands the skip-connection dependencies. That library is
#    torch-pruning (DepGraph, CVPR 2023).
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch-pruning"], check=True)

import copy, csv, gzip, io, statistics, time
from pathlib import Path
import torch, torchvision
import torch.nn.utils.prune as prune
import torch_pruning as tp
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THREADS = 4
torch.set_num_threads(THREADS)
print(f"torch {torch.__version__} | torch-pruning {tp.__version__} | device {DEVICE}")

CKPT = "/kaggle/input/shrinkwrap/s0_baseline.pt"   # <-- EDIT THIS PATH
DATA_ROOT = "/kaggle/working/data"
SCOREBOARD = "/kaggle/working/scoreboard_pruning.csv"
N_CLASSES = 10

# %% ------------------------------------------------------------------------
# 1. Data - identical transform to every other notebook. Non-negotiable.
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def imagenette(split, tf):
    try:
        return torchvision.datasets.Imagenette(DATA_ROOT, split=split, size="320px",
                                               download=True, transform=tf)
    except RuntimeError:
        return torchvision.datasets.Imagenette(DATA_ROOT, split=split, size="320px",
                                               download=False, transform=tf)


train_dl = DataLoader(imagenette("train", train_tf), batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
val_ds = imagenette("val", val_tf)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
print(f"val images: {len(val_ds)}")

# %% ------------------------------------------------------------------------
# 2. The measurement functions - the same protocol as benchmark.py.
#    IMPORTANT: latency is measured on CPU. We deploy to CPU, so a GPU
#    latency number would be measuring the wrong thing. Only the fine-tuning
#    uses the GPU.
def size_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    raw = buf.getvalue()
    return len(raw) / 1e6, len(gzip.compress(raw)) / 1e6


def params_of(model):
    """Total and non-zero params by walking modules (handles masks + quant)."""
    total = nonzero = 0
    for m in model.modules():
        if list(m.children()):
            continue
        for attr in ("weight", "bias"):
            t = getattr(m, attr, None)
            if callable(t):
                t = t()
            if torch.is_tensor(t):
                total += t.numel()
                nonzero += int((t != 0).sum())
    return total, nonzero


@torch.no_grad()
def cpu_latency(model):
    model = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    for _ in range(20):
        model(x)
    s = []
    for _ in range(100):
        t0 = time.perf_counter(); model(x); s.append((time.perf_counter() - t0) * 1000)
    s.sort()
    return statistics.median(s), s[int(0.95 * len(s)) - 1]


@torch.no_grad()
def accuracy(model):
    model = model.to(DEVICE).eval()
    correct = total = 0
    for x, y in val_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


BASE_TOP1 = 97.45   # from S0. used for retention.


def score(tag, model, note=""):
    print(f"\n=== {tag} ===  {note}")
    mb, gz = size_mb(model)
    tot, nz = params_of(model)
    p50, p95 = cpu_latency(model)
    top1 = accuracy(model)
    macs, _ = tp.utils.count_ops_and_params(model.to(DEVICE), torch.randn(1, 3, 224, 224).to(DEVICE))
    row = dict(tag=tag, size_mb=round(mb, 3), size_gz_mb=round(gz, 3),
               params=tot, params_nonzero=nz, sparsity_pct=round(100 * (1 - nz / tot), 2),
               bytes_per_param=round(mb * 1e6 / tot, 3), gmacs=round(macs / 1e9, 3),
               lat_p50_ms=round(p50, 3), lat_p95_ms=round(p95, 3),
               top1=round(top1, 2), retention=round(100 * top1 / BASE_TOP1, 2))
    for k in ("size_mb", "params", "sparsity_pct", "gmacs", "lat_p50_ms", "top1", "retention"):
        print(f"  {k:14s} {row[k]}")
    exists = Path(SCOREBOARD).exists()
    with open(SCOREBOARD, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)
    return row


def load_baseline():
    m = torchvision.models.resnet18(weights=None, num_classes=N_CLASSES)
    m.load_state_dict(torch.load(CKPT, map_location="cpu"))
    return m.eval()


# %% ------------------------------------------------------------------------
# 3. S0 recap - baseline, for reference in this notebook's own table.
score("S0-baseline", load_baseline())

# %% ========================================================================
# 4. S1a - UNSTRUCTURED pruning.  The instructive failure.
#    torch.nn.utils.prune zeroes the smallest-magnitude weights. It does NOT
#    remove them - it multiplies each weight by a 0/1 mask. The tensor is the
#    same shape, so the model runs exactly the same operations. You get
#    sparsity, and a smaller GZIP, and NOTHING ELSE.
# ===========================================================================
m1a = load_baseline()
for name, mod in m1a.named_modules():
    if isinstance(mod, (nn.Conv2d, nn.Linear)):
        prune.l1_unstructured(mod, name="weight", amount=0.50)   # zero 50% of weights
        prune.remove(mod, "weight")                               # bake the mask in

score("S1a-unstructured-50pct", m1a,
      note="50% of weights zeroed -> watch sparsity jump, latency NOT move")

# %% ========================================================================
# 5. Why S1a is slow: the dependency problem, made visible.
#    Before we can REMOVE channels we have to understand what removing one
#    channel breaks. On a ResNet, a channel feeds a skip-connection add, so
#    you cannot remove it from one branch without removing it from the other.
#    DepGraph works this out automatically. Print one group to see the
#    cascade - this is the core idea to explain in your presentation.
# ===========================================================================
demo = load_baseline()
DG = tp.DependencyGraph().build_dependency(demo, example_inputs=torch.randn(1, 3, 224, 224))
group = DG.get_pruning_group(demo.conv1, tp.prune_conv_out_channels, idxs=[2, 6, 9])
print("\nRemoving 3 channels from conv1 forces these coupled edits:")
print(group)   # every "A => B" line is a layer that MUST change too

# %% ========================================================================
# 6. S1b - STRUCTURED pruning. The real thing.
#    Remove 30% of channels everywhere. DepGraph handles every skip-connection
#    dependency for us. Channels are GONE, not masked, so the model does less
#    work -> it gets faster. But it also just lost 30% of its capacity with no
#    chance to adapt, so accuracy drops. That drop is the point of S1c.
# ===========================================================================
m1b = load_baseline().to(DEVICE)
example = torch.randn(1, 3, 224, 224).to(DEVICE)
ignored = [m for m in m1b.modules() if isinstance(m, nn.Linear) and m.out_features == N_CLASSES]

# API note: recent torch-pruning uses pruning_ratio; older used ch_sparsity.
try:
    pruner = tp.pruner.MagnitudePruner(m1b, example, importance=tp.importance.MagnitudeImportance(p=2),
                                       pruning_ratio=0.30, ignored_layers=ignored)
except TypeError:
    pruner = tp.pruner.MagnitudePruner(m1b, example, importance=tp.importance.MagnitudeImportance(p=2),
                                       ch_sparsity=0.30, ignored_layers=ignored)
pruner.step()   # actually removes the channels

score("S1b-structured-30pct", m1b,
      note="30% of channels REMOVED -> latency drops, accuracy drops, params drop")

# %% ========================================================================
# 7. S1c - fine-tune the pruned model to recover accuracy.
#    The surviving channels re-learn to cover for the removed ones. This is
#    the "iterative prune-and-fine-tune" idea, in one round. In real work you
#    prune a little, fine-tune, repeat - which recovers more.
# ===========================================================================
opt = torch.optim.AdamW(m1b.parameters(), lr=1e-4, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler("cuda")
EPOCHS_FT = 3

for ep in range(1, EPOCHS_FT + 1):
    m1b.train()
    for i, (x, y) in enumerate(train_dl, 1):
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss = lossf(m1b(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if i % 40 == 0:
            print(f"  ft ep{ep} [{i}/{len(train_dl)}] loss {loss.item():.3f}", end="\r")
    print(f"  fine-tune epoch {ep}/{EPOCHS_FT}  val {accuracy(m1b):.2f}%")

row1c = score("S1c-structured-30pct-finetuned", m1b,
              note="same fast model, accuracy recovered")

# save the pruned model object (state_dict alone can't rebuild the new shape)
m1b.zero_grad()
torch.save(m1b, "/kaggle/working/s1_pruned.pth")

# %% ========================================================================
# 8. The three-row story
# ===========================================================================
print("""
======================== S1 PRUNING RESULT ========================
  S1a unstructured : lots of zeros, SAME speed  -> pruning != speed
  S1b structured   : fewer channels, FASTER, accuracy hit
  S1c + fine-tune  : FASTER and accuracy recovered
===================================================================
The lesson, in one sentence for the presentation:
  "Zeroing weights shrinks the download; removing channels shrinks
   the compute. Only the second one makes the endpoint faster."

scoreboard_pruning.csv and s1_pruned.pth are in the Output tab.
""")
with open(SCOREBOARD) as f:
    print(f.read())
