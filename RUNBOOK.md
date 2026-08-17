# ShrinkWrap — Runbook

The exact order to run everything, from scratch to a model running on your
Intel laptop. Each step says **which machine**, **which file**, and **which
benchmark records the numbers**.

Rule of the whole project: **one measurement protocol everywhere** — batch 1,
20 warm-up, 100 timed runs, median + p95. That's why numbers from different
stages are comparable.

---

## The two machines

| Machine | Used for | Why |
|---|---|---|
| **Kaggle (GPU)** | Training stages S0–S1 | Fine-tuning needs a GPU; Kaggle is free |
| **Intel laptop** | Edge stages (OpenVINO) | This *is* your edge device — no extra hardware needed |

You do the heavy training on Kaggle, then bring two small files to the laptop.

---

## Part 1 — On Kaggle (GPU accelerator ON, Internet ON)

Run these notebooks in order. Each one appends to a scoreboard CSV in its
Output tab.

| # | File | Produces | Stats recorded by | Scoreboard |
|---|---|---|---|---|
| 1 | `kaggle/A_finetune_gpu.py` | `s0_baseline.pt` | built-in (S0 row) | — |
| 2 | `kaggle/B_benchmark_cpu.py` | S0 + S2 rows | **built-in** (= benchmark.py logic) | `scoreboard.csv` |
| 3 | `kaggle/C_pruning.py` | `s1_pruned.pth` | built-in | `scoreboard_pruning.csv` |
| 4 | `kaggle/D_onnx_export.py` | `shrinkwrap_s1c_simplified.onnx` | verifies vs PyTorch | — |

**Notebook B** note: set the accelerator to **None (CPU)** for B — you deploy
to CPU, so you measure on CPU, and it saves GPU quota. A/C/D need the GPU
(A and C fine-tune; D just exports, GPU optional).

**Download from the Output tab when done:**
- `s1_pruned.pth`  (the pruned model — optional, if you re-export)
- `shrinkwrap_s1c_simplified.onnx`  ← **this is the file the laptop needs**
- `imagenette_val.tar.gz` (from Notebook A) → unpack to a `val/` folder for accuracy

> If you already ran A/B/C, you don't have to redo them — just run **D** to get
> the ONNX, then jump to Part 2.

---

## Part 2 — On your Intel laptop (OpenVINO)

**One-time setup:**

```bash
python -m pip install --upgrade openvino nncf onnx torch torchvision pillow numpy
python -m pip install "networkx<3.5"    # NNCF's INT8 step needs networkx < 3.5
```

> If INT8 fails with `DiGraph.__new__() takes from 1 to 2 positional arguments`,
> that's the networkx clash — run the `networkx<3.5` line above and re-run.
> FP32/FP16 still convert fine without it.

Put `shrinkwrap_s1c_simplified.onnx` and your `val/` folder in the
`shrinkwrap/openvino/` directory, then:

| # | File | Produces | Stats recorded by | Scoreboard |
|---|---|---|---|---|
| 5 | `openvino/convert_and_quantize.py` | FP32 / FP16 / INT8 IR | — | — |
| 6 | `openvino/ov_benchmark.py` | edge numbers | **ov_benchmark.py** | `scoreboard_edge_intel.csv` |

**Step 5 — convert + quantise:**

```bash
cd shrinkwrap/openvino
python convert_and_quantize.py --onnx shrinkwrap_s1c_simplified.onnx --data val/
```

**Step 6 — benchmark each variant (this is where edge stats get recorded):**

```bash
python ov_benchmark.py --model ov_models/r18_fp32.xml --device CPU --tag EDGE-ov-fp32 --data val/
python ov_benchmark.py --model ov_models/r18_fp16.xml --device CPU --tag EDGE-ov-fp16 --data val/
python ov_benchmark.py --model ov_models/r18_int8.xml --device CPU --tag EDGE-ov-int8 --data val/
```

Swap `--device CPU` for `--device GPU` (Intel integrated graphics) or
`--device NPU` (Core Ultra chips) to compare — `ov_benchmark.py` prints which
devices your laptop actually has.

All six lines append to **`scoreboard_edge_intel.csv`**. That file is your
edge result.

---

## Which benchmark records what — the short version

You asked specifically about this. Here's the whole map:

| What you're measuring | Benchmark that records it | Output file |
|---|---|---|
| PyTorch models (S0, S1, S2) | **`benchmark.py`** (its logic is baked into notebooks B & C) | `scoreboard*.csv` |
| An ONNX file directly | `benchmark.py --onnx model.onnx --data val/` | `scoreboard.csv` |
| **Intel** OpenVINO (CPU/iGPU/NPU) | **`ov_benchmark.py`** | `scoreboard_edge_intel.csv` |
| **Jetson** TensorRT (later) | **`trt_benchmark.py`** | `scoreboard_edge.csv` |

Same columns, same protocol in all of them — that's deliberate, so every row
is comparable.

---

## Part 3 — Later, when the Jetson arrives

Nothing above changes. You already have the ONNX. On the Jetson:

```bash
cd shrinkwrap/jetson
bash build_engines.sh shrinkwrap_s1c_simplified.onnx
python3 trt_benchmark.py --engine r18_fp16.engine --tag EDGE-fp16 --data val/
```

Same ONNX, different toolkit (TensorRT instead of OpenVINO), same benchmark
protocol → `scoreboard_edge.csv`. Then you can put Intel and Jetson numbers
side by side.

---

## The finish line

When Part 2 is done you'll have a table like this — the same model, measured
from cloud training all the way to your laptop's silicon:

| Stage | Where | Size | p50 latency | Top-1 |
|---|---|---|---|---|
| S0 baseline | Kaggle CPU | 44.8 MB | (measured) | 97.45% |
| S1 pruned | Kaggle CPU | 21.9 MB | (measured) | 94.32% |
| S2 quantised | Kaggle CPU | 11.3 MB | (measured) | 97.55% |
| EDGE-ov-fp16 | **Intel laptop** | (measured) | (measured) | ≈ baseline |
| EDGE-ov-int8 | **Intel laptop** | (measured) | (measured) | (needs calib) |

That last block — a real model running on real edge silicon, with numbers — is
the deliverable.
