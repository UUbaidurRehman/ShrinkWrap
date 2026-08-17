# Pruning — Study Sheet

The one page to read before presenting. If you can say the **bold** sentences
in your own words, you can defend the pruning slides.

---

## 1. What pruning is

A trained network is over-parameterised — many weights contribute almost
nothing to the output. **Pruning removes the parts that matter least, to make
the model smaller or faster, then fine-tunes to recover the lost accuracy.**

It answers a different question than quantisation:

- **Quantisation** keeps every number, stores each in fewer bits (FP32 → INT8).
- **Pruning** removes numbers entirely.

That is why the scoreboard tracks both `params` and `bytes_per_param` — the two
techniques move different columns.

---

## 2. The distinction the whole stage rests on

There are two kinds of pruning, and **only one of them makes the model faster.**

### Unstructured pruning
Zero out individual weights, wherever they are — the smallest-magnitude ones.
The weight tensor stays the *same shape*; the pruned weights become zeros.

- Result: a sparse matrix. Compresses well (small gzip), same shape.
- **The zeros are still multiplied on ordinary CPU/GPU hardware, so there is no
  speedup.** You need special sparse kernels to skip them, and standard
  deployment stacks don't have them.
- Tool: `torch.nn.utils.prune` (built into PyTorch). Masking only.

### Structured pruning
Remove entire **channels / filters** — whole slices of the network.

- Result: a genuinely smaller network. Fewer channels = fewer multiply-adds
  (FLOPs) = **real wall-clock speedup.**
- Costs more accuracy per parameter removed, because you're cutting coarser.
- Needs dependency handling (see §3).

> **Say this out loud:** "Zeroing weights shrinks the download. Removing
> channels shrinks the compute. Only removing channels makes the endpoint
> faster." This one sentence is the point of the whole stage.

---

## 3. Why structured pruning is hard on a ResNet — the skip-connection problem

ResNet has residual connections: `out = F(x) + x`. The two things being added
must have the **same number of channels**.

So if you remove channel 5 from one branch, you must remove it from the other
branch too — and from every layer feeding either one. Remove a channel in the
wrong place and you get:

```
RuntimeError: The size of tensor a (64) must match tensor b (62)
```

**This coupling is exactly why ResNet-18 was chosen for the project rather than
a plain CNN** — it forces you to confront the hardest, most realistic problem
in pruning instead of skipping it.

The solution is a **dependency graph**: trace which layers are tied together
and prune each coupled group as a unit. The library `torch-pruning` (DepGraph,
CVPR 2023) builds this graph automatically. Notebook C prints one group so you
can see a single channel removal cascade into ~15 coupled edits across the
network — that printout is worth showing live.

---

## 4. The workflow: iterative prune-and-fine-tune

Pruning damages accuracy. You get it back by fine-tuning: the surviving
channels re-learn to cover for the removed ones.

**Do not prune everything at once.** Prune a little (say 10–30%), fine-tune,
measure, repeat. Iterative pruning recovers far more accuracy than one big cut,
because the network adapts gradually.

The three rows Notebook C produces show the arc:

| Row | What | Expected signature |
|---|---|---|
| S1a | unstructured 50% | sparsity ↑, params same, **latency unchanged** |
| S1b | structured 30% | params ↓, FLOPs ↓, **latency ↓**, accuracy ↓ |
| S1c | S1b + fine-tune | same speed as S1b, **accuracy recovered** |

---

## 5. How importance is decided (what gets pruned)

You need a rule for *which* weights or channels matter least:

- **Magnitude** — smallest absolute weights (or smallest L2-norm channels) go
  first. Simple, surprisingly strong, and what Notebook C uses.
- **Taylor / gradient-based** — estimate how much the loss would rise if a
  channel were removed; drop the ones that barely move the loss. More accurate,
  needs a backward pass.

Magnitude is the honest default to present; mention Taylor as the more
sophisticated alternative you could try.

---

## 6. Likely questions, and honest answers

**"Why not just quantise, since it gave 4× with no accuracy loss?"**
Because they stack. Pruning removes channels, quantisation shrinks what's left.
The project's goal is the full ladder and the trade-off curve, not one trick.

**"Did unstructured pruning fail?"**
It didn't fail — it did exactly what it does: sparsity without speed. Measuring
that clearly, rather than assuming pruning always helps latency, is a result.

**"How much can you prune before it breaks?"**
That's what the sensitivity analysis is for — early layers tolerate less
pruning than later ones. It's an empirical curve, not a fixed number.

**"Is this the same as dropout?"**
No. Dropout randomly deactivates units *during training* for regularisation and
keeps them all at inference. Pruning *permanently removes* units to make the
deployed model smaller.

---

## 7. Coursera / course pointers (the supervisor's ask)

Search these; any one covers the theory well enough to speak to it:

- **DeepLearning.AI — "Machine Learning in Production" (MLOps specialisation):**
  the model-optimisation / edge-deployment week covers pruning and quantisation
  in the exact deploy context of this project.
- **"TinyML" / efficient-deep-learning material (MIT 6.5940, Han et al.,
  freely on YouTube):** the canonical lectures on pruning, the pruning-and-
  fine-tuning loop, and the magnitude-vs-structured distinction.
- Original papers if asked: Han et al. 2015 (*Learning both Weights and
  Connections* — unstructured), Li et al. 2016 (*Pruning Filters for Efficient
  ConvNets* — structured), Fang et al. 2023 (*DepGraph* — the dependency
  solution you're using).

You don't need all of it for tomorrow. §2 and §3 are the load-bearing ideas.
