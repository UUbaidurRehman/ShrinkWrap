# ShrinkWrap — Week 1 Results

**Ubaid ur Rehman · 20 July 2026**

Baseline established and first compression stage measured. Two rows of the
scoreboard are real.

---

## The scoreboard so far

| Stage | Size (raw) | Size (gz) | Params | bytes/param | p50 | p95 | Top-1 | Retention |
|---|---|---|---|---|---|---|---|---|
| **S0** FP32 baseline | 44.80 MB | 41.57 MB | 11,181,642 | 4.00 | 45.82 ms | 53.20 ms | 97.45% | 100% |
| **S2** INT8 static PTQ | 11.31 MB | 9.45 MB | 11,181,642 | 1.01 | 22.69 ms | 40.79 ms | 97.55% | 100.1% |
| | **3.96× smaller** | | *unchanged* | **4× denser** | **2.02× faster** | 1.30× faster | *no change* | |

Measurement protocol: Kaggle CPU session, 4 threads pinned, batch size 1,
20 warm-up iterations discarded, 100 timed iterations, median and p95
reported. Imagenette val, 3,925 images. Identical protocol for both rows.

Setup: ResNet-18 pretrained on ImageNet-1k, head replaced with a 10-class
layer, fine-tuned 5 epochs on Imagenette-320. INT8 via static post-training
quantisation with Conv+BN+ReLU fusion, calibrated on 256 images.

---

## Reading the results honestly

### 1. The accuracy did not improve

Top-1 went from 97.45% to 97.55%, which looks like quantisation *helped*.
It did not. That gap is **3.9 images out of 3,925**.

With n = 3,925 and p ≈ 0.975, the standard error on a single accuracy
estimate is **0.25 percentage points**, so the 95% confidence interval on
each measurement is roughly ±0.5 points. The observed difference is 0.28
standard errors — indistinguishable from zero.

**The correct claim: INT8 quantisation cost no measurable accuracy.** That
is a strong result on its own, and it is a more defensible sentence than
"quantisation improved accuracy", which the data does not support.

### 2. The 4× size reduction is exactly arithmetic, not a surprise

| | Params × bytes | Predicted | Observed |
|---|---|---|---|
| FP32 | 11,181,642 × 4 | 44.73 MB | 44.80 MB |
| INT8 | 11,181,642 × 1 | 11.18 MB | 11.31 MB |

The residual (~0.1 MB) is quantisation scales, zero-points and serialisation
overhead. This confirms what quantisation actually is: **the parameter count
never changed.** Every one of the 11.18 M parameters is still there — each is
just stored in one byte instead of four.

This is the distinction that `bytes_per_param` now makes explicit in the
scoreboard, and it is the reason pruning is a genuinely different operation
rather than "more compression":

- **Quantisation** → params constant, bytes/param 4.00 → 1.01
- **Pruning** → params falls, bytes/param stays put

### 3. The speedup is smaller at the tail than at the median

This is the most interesting number in the run and the easiest to miss:

| | p50 | p95 | tail spread |
|---|---|---|---|
| FP32 | 45.82 ms | 53.20 ms | 1.16× |
| INT8 | 22.69 ms | 40.79 ms | **1.80×** |
| speedup | **2.02×** | **1.30×** | |

Quantisation doubled the median but only improved the 95th percentile by 30%.
The INT8 model's latency distribution is markedly less consistent than the
FP32 model's.

This matters because a deployed endpoint is judged on its tail, not its
median — p95 is what a user actually experiences on a bad request. A headline
of "2× faster" would be quietly overselling it.

Worth investigating in week 5, when the model moves to ONNX Runtime: the
likely culprits are the quantise/dequantise stubs at the model boundary and
less mature INT8 kernel dispatch, both of which ONNX Runtime handles
differently. If the tail tightens after export, that is a real finding.

---

## One bug found

The first version of the harness reported the INT8 model as having **4,830
parameters**. It has 11,181,642.

Cause: the counter scanned `state_dict()` for floating-point tensors. A
quantised `Conv2d` stores its weights inside `_packed_params` as int8, so
every convolution was silently skipped and only the leftover scales and
zero-points were counted.

Fixed by walking modules instead of the state dict, and calling `.int_repr()`
on quantised tensors. The fix also correctly excludes BatchNorm
`running_mean` / `running_var`, which are buffers, not parameters — that is
why the corrected count is 11,181,642 rather than the 11,191,242 originally
printed (the difference is exactly 9,600 BN buffer entries).

**The size, latency and accuracy figures were never affected** — those are
measured directly. Only the parameter and sparsity columns were wrong, and
those become load-bearing in week 3 when pruning starts, so the fix landed
before it could do damage.

---

## Decision needed: Imagenette may be too easy

97.45% baseline accuracy leaves very little room for compression damage to
show up. If every stage of the ladder scores between 96% and 98%, the
accuracy axis of the trade-off study carries almost no information, and the
central question — *what does compression cost?* — gets the answer "nothing
visible", which is not very interesting.

Three options:

1. **Switch to Imagewoof.** Same size, same format, same pipeline (a URL
   change), but all 10 classes are dog breeds, so it is a fine-grained task
   where models typically land in the 85–90% range. Far more headroom to see
   compression damage. Cost: re-run Notebook A, ~15 minutes of GPU quota.
2. **Keep Imagenette, add the field set.** The 100 self-labelled real-world
   photos already in the plan become the harder evaluation, testing whether
   compression damage shows up out-of-distribution even when it is invisible
   on clean data. Cost: nothing extra, it was already scheduled.
3. **Both.** Imagewoof as the primary benchmark, field set as the
   out-of-distribution check.

Option 3 is the strongest, and the marginal cost over the current plan is
about one extra GPU run. Worth raising at the meeting.

---

## Next: week 3, structured pruning

S1 is the stage where the skip connections finally bite. Channels feeding a
residual add cannot be pruned independently on each branch — the two tensors
have to stay the same shape to be summed. That coupling is the reason
ResNet-18 was chosen for this project rather than a plain feed-forward CNN.

Expected shape of the result, to be checked against reality:

- params **falls**, bytes/param stays at 4.00 (the opposite signature to S2)
- unstructured pruning: `size_gz_mb` drops sharply, `size_mb` and latency
  barely move
- structured pruning: real latency improvement, and a real accuracy cost
