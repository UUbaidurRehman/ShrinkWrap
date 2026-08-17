# ShrinkWrap

**Taking one model from checkpoint to live endpoint.**

A trained checkpoint is not a product — it is a 45 MB file that only runs on
the laptop that made it. This repository follows a single ResNet-18, fine-tuned
on Imagenette, down a fixed five-stage path to a live public endpoint: prune it,
quantise it, reduce its computation graph, wrap it in a container, ship it.

Every stage is scored by the same benchmark harness under the same protocol, so
the cost of each step is a **measured number rather than an assumption**.

---

## Scoreboard

| Stage | What changed | Size | GMACs | params | p50 | Top-1 | Retention |
|---|---|---:|---:|---:|---:|---:|---:|
| **S0** Baseline | ResNet-18, FP32 | 44.80 MB | 1.82 | 11.18 M | 29.7 ms | 97.45% | 100% |
| **S1** Pruned | 30% channels removed + fine-tune | 21.93 MB | 0.91 | 5.47 M | 20.9 ms | 94.32% | 96.8% |
| **S2** Quantised | INT8 weights + activations | 11.31 MB | — | 11.18 M | 22.7 ms | 97.55% | 100.1% |
| **S3** Graph-reduced | ONNX export, Conv+BN folded | 20.84 MB | — | 11.18 M | — | — | matches torch 1.2e-6 |
| **Edge (Intel)** | OpenVINO INT8 on CPU | **5.64 MB** | — | — | 15.1 ms | 30.2 ms | 94.57% |

Machine-readable: [`results/scoreboard.csv`](results/scoreboard.csv) (quantisation
session) · [`results/scoreboard_pruning.csv`](results/scoreboard_pruning.csv) (pruning session)

> Latency is session-relative — S1 and S2 were measured in different Kaggle
> sessions, so compare within a session, not across. S0's p50 differs between
> them (29.7 vs 45.8 ms) for exactly this reason.

**S2 (quantise): 3.96× smaller, no measurable accuracy cost** — the +0.10 pt
change is 3.9 images out of 3,925, inside the ±0.5 pt interval. See
[`results/week1.md`](results/week1.md).

**S1 (prune): half the parameters and compute for 3.1 points of accuracy** —
and it proves the core lesson. Unstructured pruning at 50% sparsity left GMACs
and latency *unchanged*; only structured channel removal made the model faster.
See [`results/s1-pruning.md`](results/s1-pruning.md).

Pruning and quantisation attack different columns and **stack**: pruning removed
channels (11.18 M → 5.47 M params), quantisation shrinks what's left (4 → 1
byte/param). The next experiment is S1c → quantise, targeting ~5.5 MB.

---

## Measurement protocol

Fixed for the whole project. Changing it invalidates every earlier row.

| | |
|---|---|
| Hardware | Kaggle CPU session, 4 vCPU |
| Threads | pinned to 4 |
| Batch size | 1 — an endpoint serves one request at a time |
| Warm-up | 20 iterations, discarded |
| Timed | 100 iterations |
| Reported | median (p50) and 95th percentile — never the mean |
| Eval set | Imagenette val, 3,925 images, resize 256 → centre-crop 224 |

A latency number without a stated protocol is not evidence. A Kaggle CPU
container was chosen over a laptop deliberately: no thermal throttling, no
background load, and anyone can reproduce it.

---

## Why `bytes_per_param` is in the table

Quantisation and pruning both shrink a file, and file size alone cannot tell
them apart. One derived number can:

| | params | bytes/param |
|---|---|---|
| **Quantisation** | unchanged | falls (4.00 → 1.01) |
| **Pruning** | falls | unchanged |

The S0 → S2 numbers confirm this exactly: 11,181,642 params × 4 bytes = 44.73 MB
predicted against 44.80 MB observed; × 1 byte = 11.18 MB against 11.31 MB
observed. Quantisation removed no parameters at all — it stored each one in a
quarter of the space.

---

## Repository layout

```
benchmark.py            the measurement harness — every number comes from here
kaggle/
  A_finetune_gpu.py     fine-tune ResNet-18 on Imagenette   [Kaggle, GPU on]
  B_benchmark_cpu.py    score S0, quantise, score S2        [Kaggle, GPU off]
results/
  scoreboard.csv        the numbers, appended one row per stage
  week1.md              baseline + INT8 write-up
docs/
  ShrinkWrap-proposal.docx
```

Checkpoints (`*.pt`), the ONNX exports and the datasets are **not** committed —
see [`.gitignore`](.gitignore). They are reproducible from `kaggle/A_finetune_gpu.py`,
and what is actually worth versioning is the measurements they produce.

---

## Reproducing this

```bash
# verify the harness works — no model or dataset needed
python benchmark.py --demo

# score a checkpoint
python benchmark.py --torch s0_baseline.pt --data data/imagenette/val --tag S0-baseline

# score an ONNX export
python benchmark.py --onnx s3_optimised.onnx --data data/imagenette/val --tag S3-graph
```

On Kaggle, run `kaggle/A_finetune_gpu.py` with the GPU accelerator on and
Internet enabled, then `kaggle/B_benchmark_cpu.py` with the accelerator set to
**None** — the deployment target is CPU, so CPU is where latency gets measured,
and a CPU session costs no GPU quota.

---

## Stack

`PyTorch` · `torchvision` · `torchao` · `ONNX` · `ONNX Runtime` · `FastAPI` ·
`Docker` · `Hugging Face Spaces` · `Azure Container Apps`

## Scope

Deliberately narrow: one model, one dataset, one endpoint. No object detection,
no LLMs, no training from scratch, no Kubernetes. One model taken down a
complete ladder answers the question better than three taken partway.

---

*Internship project · Ubaid ur Rehman · [@UUbaidurRehman](https://github.com/UUbaidurRehman)*
