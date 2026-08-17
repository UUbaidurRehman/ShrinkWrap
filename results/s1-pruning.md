# ShrinkWrap — S1 Pruning Results

**Ubaid ur Rehman**

The pruning stage, run as three rows so the central lesson is a measured fact
rather than a claim. Every prediction from the study sheet held.

---

## The three rows

All four rows below are from **one Kaggle session** (torch 2.10, torch-pruning
1.6.0), CPU latency, batch 1, 4 threads — internally comparable. Latency is
session-relative, so compare within this table, not against the quantisation
run's numbers.

| Stage | Size | GMACs | params | sparsity | p50 | Top-1 | Retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S0** baseline | 44.8 MB | 1.822 | 11.18 M | 0% | 29.7 ms | 97.45% | 100% |
| **S1a** unstructured 50% | 44.8 MB | 1.822 | 11.18 M | **50%** | 29.9 ms | 96.38% | 98.9% |
| **S1b** structured 30% | 21.9 MB | **0.905** | **5.47 M** | 0% | 21.2 ms | 26.32% | 27.0% |
| **S1c** S1b + fine-tune | 21.9 MB | 0.905 | 5.47 M | 0% | **20.9 ms** | **94.32%** | **96.8%** |

---

## S1a — unstructured pruning: the point proven

Half the weights are zero (49.96% sparsity), and yet:

- **GMACs: 1.822 → 1.822 — identical.** This is the smoking gun. The number of
  multiply-accumulate operations did not change, because the zeros are still
  there and still get multiplied.
- **Latency: 29.7 → 29.9 ms — no improvement** (it even ticked *up*, which is
  measurement noise, but the honest reading is "unchanged").
- **Raw size: 44.8 → 44.8 MB — unchanged.** The tensor is the same shape.
- **The only thing that moved: gzip size, 41.6 → 24.3 MB.** A tensor half full
  of zeros compresses far better.

> **This is the whole argument in one row.** Unstructured pruning shrank the
> *download* by 42% and changed the *compute* by exactly nothing. If you only
> looked at the gzip column you would think you'd made the model efficient.
> GMACs and latency say otherwise.

---

## The dependency cascade — why structured pruning needs a graph

Removing **3 channels from `conv1`** forced **16 coupled edits** across the
network. The printout shows the exact chain the study sheet described:

```
conv1  →  bn1  →  relu  →  maxpool  →  AddBackward (the residual add)
                                    ↘  layer1.0.conv1 (input channels)
```

The residual `AddBackward` nodes are the skip connections. Because
`out = F(x) + x` needs both sides to match, pruning `conv1` propagates all the
way into `layer2.0.downsample` and `layer2.0.conv1`. Doing this by hand is how
you get the `size of tensor a (64) must match tensor b (62)` error — DepGraph
does all 16 edits automatically.

**This is the single best thing to show live in the presentation.** It is
concrete proof that you understand *why* structured pruning is hard, not just
that it is.

---

## S1b — structured pruning: the raw cost, unhidden

Removing 30% of channels genuinely rebuilt a smaller network:

- **params: 11.18 M → 5.47 M** (−51%)  ·  **GMACs: 1.822 → 0.905** (−50%)
- **size: 44.8 → 21.9 MB, latency: 29.7 → 21.2 ms** — real, because real
  compute is gone.
- **accuracy: 97.45% → 26.32%.** A collapse.

Two honest lessons here:

1. **A 30% channel ratio removed ~50% of the parameters and compute.** Pruning
   30% of channels shrinks *both* the input and output dimension of each weight
   matrix, so the effect compounds (roughly 0.7 × 0.7 ≈ 0.49). Worth stating so
   the "30% → 50%" gap doesn't look like an error.
2. **One-shot pruning is destructive.** Cutting 30% of channels in a single
   step with no chance to adapt dropped accuracy to near-random. This is
   *exactly why* the prune-and-fine-tune loop exists. S1b is not a failure — it
   is the "before" that makes S1c meaningful.

---

## S1c — fine-tuning: the recovery

Three epochs of fine-tuning, on the same smaller network:

- **26.32% → 94.32%** top-1. Almost all of it back.
- **Latency unchanged (20.9 ms)** — fine-tuning re-learns weights, it doesn't
  add channels back, so the model stays fast.
- **Final retention vs baseline: 96.8%** — 3.1 points of accuracy traded for
  half the size and compute.

The surviving channels re-learned to cover for the removed ones. With iterative
pruning (prune 10%, fine-tune, repeat) you would typically recover even more —
a natural next experiment.

---

## FLOPs are not latency — the deployment caveat

GMACs fell **2.0×** (1.822 → 0.905) but latency only fell **1.42×** (29.7 →
20.9 ms). Halving the math did not halve the time.

Why: not all layers are compute-bound. Memory access, kernel-launch overhead,
and layers that weren't pruned all cost time that FLOPs don't capture. **This is
why the project measures wall-clock latency directly and does not report FLOP
reduction as if it were speedup** — a mistake a lot of pruning papers make.

---

## Where S1 leaves the project

Pruning (S1c) and quantisation (S2) attack different columns and **stack**:

- pruning removed *channels* → params 11.2 M → 5.47 M
- quantisation shrinks *what's left* → 4 bytes/param → 1

The natural next step is **S1c → quantise**, which should land near ~5.5 MB and
compound both speedups. That is the real argument for the whole ladder: no
single trick, but a sequence where each stage does something the others can't.

---

## Scoreboard signatures — all confirmed

| Prediction (study sheet) | Result |
|---|---|
| unstructured: sparsity ↑, params same, latency unchanged | ✅ 50% sparse, GMACs & latency flat |
| structured: params ↓, FLOPs ↓, latency ↓, accuracy ↓ | ✅ −51% params, −50% GMACs, faster, 97→26% |
| fine-tune: same speed, accuracy recovered | ✅ 20.9 ms held, 26 → 94% |
