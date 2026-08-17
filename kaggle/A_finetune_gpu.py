# ShrinkWrap - Notebook A: fine-tune the baseline  [RUN ON KAGGLE **GPU**]
# =========================================================================
# Produces the S0 checkpoint. This is the ONLY notebook that needs a GPU.
#
# BEFORE YOU RUN - in the Kaggle right-hand sidebar:
#   Accelerator .... GPU T4 x2  (or P100)
#   Internet ....... ON      <-- required, downloads weights + dataset
#
# Runtime: ~10-15 min on P100. Costs ~0.25 hr of your 30 hr/week GPU quota.
#
# OUTPUT (grab from the notebook's "Output" tab when it finishes):
#   s0_baseline.pt          <- the checkpoint. Everything else in the project
#                              is a transformation of this file.
#   imagenette_val.tar.gz   <- the val set, so you can benchmark off-Kaggle
#
# Paste each "# %%" block into its own Kaggle cell, or just run the whole file.

# %% ----------------------------------------------------------------------
# 1. Setup
import time, os, tarfile
import torch, torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
assert DEVICE == "cuda", "Turn the GPU accelerator on in the sidebar - CPU fine-tuning will take hours."

DATA_ROOT = "/kaggle/working/data"
OUT_CKPT = "/kaggle/working/s0_baseline.pt"
EPOCHS = 5
BATCH = 64
LR = 3e-4

# %% ----------------------------------------------------------------------
# 2. Imagenette: 10 real ImageNet classes, 320px edition (~325 MB)
#    Full ImageNet-1k is ~150 GB - this is the whole reason we use Imagenette.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
# NOTE: val_tf must match measure_accuracy() in benchmark.py exactly
#       (resize 256 -> centre-crop 224 -> normalise). If these ever drift
#       apart, every accuracy number in the scoreboard becomes meaningless.
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def imagenette(split, tf):
    try:
        return torchvision.datasets.Imagenette(
            DATA_ROOT, split=split, size="320px", download=True, transform=tf)
    except RuntimeError:          # already downloaded -> download=True raises
        return torchvision.datasets.Imagenette(
            DATA_ROOT, split=split, size="320px", download=False, transform=tf)


train_ds = imagenette("train", train_tf)
val_ds = imagenette("val", val_tf)
CLASSES = train_ds.classes
print(f"train {len(train_ds)} | val {len(val_ds)} | {len(CLASSES)} classes")

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True)
val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)

# %% ----------------------------------------------------------------------
# 3. ResNet-18, pretrained on ImageNet, head swapped for 10 classes.
#    We fine-tune rather than train from scratch: this project is about what
#    happens AFTER training, so training is not the interesting part.
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(DEVICE)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
lossf = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def evaluate():
    model.eval()
    correct = total = 0
    for x, y in val_dl:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


# %% ----------------------------------------------------------------------
# 4. Fine-tune
best = 0.0
for ep in range(1, EPOCHS + 1):
    model.train()
    t0, run = time.time(), 0.0
    for i, (x, y) in enumerate(train_dl, 1):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss = lossf(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run += loss.item()
        if i % 40 == 0:
            print(f"  ep{ep} [{i}/{len(train_dl)}] loss {run/i:.4f}", end="\r")
    sched.step()
    acc = evaluate()
    print(f"epoch {ep}/{EPOCHS}  loss {run/len(train_dl):.4f}  val top-1 {acc:.2f}%  ({time.time()-t0:.0f}s)")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), OUT_CKPT)
        print(f"  saved -> {OUT_CKPT}")

print(f"\nBEST val top-1: {best:.2f}%   <-- this is your S0 baseline accuracy")
print(f"checkpoint size: {os.path.getsize(OUT_CKPT)/1e6:.2f} MB")

# %% ----------------------------------------------------------------------
# 5. Pack the val set so you can benchmark anywhere, on the same images.
#    benchmark.py expects ImageFolder layout: val/<class>/*.JPEG
val_dir = os.path.join(DATA_ROOT, "imagenette2-320", "val")
with tarfile.open("/kaggle/working/imagenette_val.tar.gz", "w:gz") as t:
    t.add(val_dir, arcname="val")
print("packed val set ->", "/kaggle/working/imagenette_val.tar.gz")

print("""
DONE. Now:
  1. Open the notebook's Output tab and download s0_baseline.pt and
     imagenette_val.tar.gz.
  2. Run Notebook B (CPU only - do NOT waste GPU quota on benchmarking).
""")
