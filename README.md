<div align="center">

# ASC-U-Net

**Adaptive Semantic Context Learning for 3D Medical Image Segmentation**

Variable-size volumetric inputs · Shared U-Net backbone · Context-aware semantic fusion · Conditional computation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-3D%20Segmentation-397D78)
![Status](https://img.shields.io/badge/Status-Research%20prototype-D69E35)

[Overview](#overview) · [Architecture](#architecture) · [Quick start](#quick-start) · [Training](#training-on-medical-images) · [Experiments](#experimental-roadmap) · [Development evidence](#reported-development-evidence) · [Limitations](#limitations)

</div>

> **Research status.** ASC-U-Net is an experimental framework, not a validated clinical system or a demonstrated state-of-the-art segmentation method. The original implementation supports end-to-end supervised training and conditional inference. Formal medical-image accuracy and efficiency comparisons are still pending. The optional research extension described below is separate from the original repository.

## Overview

Patch-based 3D segmentation trades anatomical coverage against spatial detail and memory consumption. A fixed local patch may contain enough information to delineate an organ, yet not enough information to reliably identify it. Conversely, increasing the field of view (FOV) for every patch can waste computation and may introduce irrelevant evidence.

ASC-U-Net investigates whether a segmentation network can learn to use **different amounts of visual context for different regions**, while retaining a high-resolution local prediction grid and a common U-Net backbone. Inspired by variable-length visual representations, it supports dynamic spatial shapes and optional global token interaction rather than requiring every input to have the same dimensions.

The project separates three questions that should not be conflated:

| Research question | Experimental comparison |
| :--- | :--- |
| Does additional visual context improve segmentation? | Local U-Net vs. larger-input U-Net vs. fixed-context ASC |
| Can multi-context supervision improve local representations? | Matched local training vs. context training, both evaluated locally |
| Can the model decide when extra computation is worthwhile? | Fixed, random, entropy and learned policies at matched budgets |

### Visual guide

| Figure | What it shows | Evidence type |
| :--- | :--- | :--- |
| [Architecture and routing](#architecture) | Shared local/context pathways and conditional execution | Implemented design |
| [Field of view and compute](#field-of-view-and-compute) | Input size, token count and context acquisition cost | Calculated from configuration |
| [Training budget](#1-establish-a-trustworthy-baseline) | Iterations and approximate GPU hours | Report-based estimate |
| [Learning dynamics](#training-dynamics-to-measure) | How to separate memorization, generalization and context benefit | Schematic; no measured Dice |
| [Routing efficiency](#4-evaluate-adaptive-compute) | Utility and matched-budget evaluation | Analytical illustration |
| [Development results](#reported-development-evidence) | Synthetic success counts and GPU memory | Reported observations |

All diagrams and charts are embedded using Mermaid; no image assets or external chart services are required. Numerical tables and text summaries provide fallbacks for Markdown renderers without XY-chart support.


## Architecture

### Shared local–context segmentation

A local ROI and larger nested crops are sampled from the same volume. The encoder is shared across all crops. Context features are optionally mixed using a large-kernel CNN or global attention, physically aligned to the local feature grid, and fused with local bottleneck features. The decoder predicts the **same local ROI** for all candidates, using local skip connections.

```mermaid
flowchart TD
    V[3D medical volume] --> L[High-resolution local ROI]
    V --> C[Nested context crop]
    L --> E1[Shared CNN encoder]
    C --> E2[Shared CNN encoder]
    E1 -. shared weights .- E2
    E2 --> T[Identity / CNN / global attention]
    T --> A[Physical grid alignment]
    E1 --> F[Context fusion]
    A --> F
    E1 -->|Local skip connections| D[Shared decoder]
    F --> D
    D --> Y[Local segmentation logits]
    classDef input fill:#e7f2f8,stroke:#5688a5,color:#183649
    classDef module fill:#eee9f7,stroke:#8873ae,color:#30214e
    classDef output fill:#e2f1e9,stroke:#4e9377,color:#183e30
    class V,L,C input
    class E1,E2,T,A,F,D module
    class Y output
```

Let `X₀` denote the local crop and `Xₖ` a larger candidate. With shared encoder `E` and decoder `D`, the original model computes:

$$
F_0=E(X_0),\qquad F_k=E(X_k),\qquad
\widetilde F_k=\operatorname{Align}(T(F_k)).
$$

The default gated residual fusion is conceptually

$$
F'_0=F_0+A\odot R(F_0,\widetilde F_k),
$$

where the fusion gate modulates a learned context residual. Local skip features remain available to the decoder. A gate operates **after** context computation; it is not the routing policy and does not itself save encoder computation.

### Adaptive context inference

The gain head estimates the reduction in segmentation error obtainable from an additional candidate. The default target is the signed mean voxelwise cross-entropy difference over valid local voxels:

$$
G_k=\frac{1}{|\Omega|}\sum_{p\in\Omega}
\left[\ell(z_0(p),y_p)-\ell(z_k(p),y_p)\right].
$$

Positive gain denotes improvement; negative gain denotes harm. The predictor receives local features, local prediction statistics and candidate geometry, not the unobserved context or ground truth. The routing utility is

$$
a^*=\arg\max_{k\in\{0,\ldots,K\}}\left(\widehat G_k-\lambda C_k\right),
\qquad G_0=C_0=0.
$$

```mermaid
flowchart TD
    X[Local ROI] --> E[Local encoder and decoder]
    E --> P[Local logits and features]
    P --> G[Predict candidate gains]
    G --> R{Positive cost-adjusted utility?}
    R -->|No| O[Return local prediction]
    R -->|Yes| C[Fetch selected context only]
    C --> F[Shared encoder and context fusion]
    P --> F
    F --> D[Decode refined local prediction]
    D --> O
    classDef decision fill:#fff0d9,stroke:#b98a41,color:#523610
    classDef output fill:#e2f1e9,stroke:#4e9377,color:#183e30
    class R decision
    class O output
```

The original `predict_adaptive()` implementation requests and encodes only the selected context. Oracle analysis instead observes labels and evaluates all candidates; it is never a deployable prediction path. The default relative-voxel cost is a proxy, not measured latency or FLOPs.

### Training stages

```mermaid
flowchart LR
    A["A · Local supervised training"] --> B["B · Multi-context segmentation"]
    B --> C["C · Gain prediction"]
    C -. optional .-> D["D · Joint training"]
    C --> E[Adaptive inference]
    D --> E
    classDef stage fill:#e7f2f8,stroke:#5688a5,color:#183649
    classDef result fill:#e2f1e9,stroke:#4e9377,color:#183e30
    class A,B,C,D stage
    class E result
```

| Stage | Trainable components | Objective |
| :--- | :--- | :--- |
| A | Local encoder and decoder | Supervised local segmentation |
| B | Shared segmentation network and context modules | Local + candidate segmentation losses |
| C | Gain predictor only | Regress detached, measured gains |
| D (optional) | Segmentation and gain modules | Joint supervised objectives |

The original supervised segmentation criterion combines cross-entropy and soft Dice. Stage C freezes the segmentation network and retains its evaluation mode. In-sample gain targets can collapse when the backbone memorizes training cases; independent patient-level gain supervision is recommended before interpreting routing performance.

## Quick start

### Installation

Requirements: Python 3.10 or newer, PyTorch 2.4 or newer, NumPy, PyYAML and h5py. GPU training requires a CUDA-enabled PyTorch build compatible with the installed NVIDIA driver.

```bash
git clone https://github.com/stap1e/ASC-UNet.git
cd ASC-UNet
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell), then install dependencies:

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If GPU training is intended but CUDA is unavailable, install the appropriate CUDA-enabled PyTorch wheel from the [official PyTorch installation page](https://pytorch.org/get-started/locally/).

### Run without medical data

```bash
python scripts/asc_unet_example.py --device cpu --threads 2
```

This example exercises local forward/backward computation, context fusion and adaptive inference. A short synthetic training run can also be executed:

```bash
python scripts/asc_unet_example.py --device cpu --threads 2 --train --steps_a 2 --steps_b 2 --steps_c 2 --eval_every 2 --train_volumes 8 --gain_volumes 8 --test_volumes 8 --out synthetic_report.json
```

These commands are smoke tests, not accuracy benchmarks. No medical dataset or pretrained checkpoint is required for the CPU example.

## Training on medical images

### Dataset preparation

The standalone runner expects preprocessed HDF5 volumes, supplied separately by the user:

```text
dataset/
├── train_l.txt
├── val.txt
└── labeled_h5/
    ├── case_001.h5
    ├── case_002.h5
    └── ...
```

Each split file contains one case ID per line, without `.h5`. Each HDF5 file contains `image` and `label` arrays of shape `[D, H, W]`. Images are read as floating-point arrays; labels must use integer class indices (background `0`, foreground `1` through `nclass - 1`, ignored voxels `255` where applicable). Prepare consistent image intensity preprocessing, anatomical orientation, spacing and label mapping before training. Keep patient-level splits disjoint.

| Preset | Labeled training cases | Configuration |
| :--- | ---: | :--- |
| FLARE20 | 20 | `configs/flare/flare20.yaml` |
| FLARE40 | 40 | `configs/flare/flare40.yaml` |
| AMOS80 | 80 | `configs/amos/amos80.yaml` |
| AMOS120 | 120 | `configs/amos/amos120.yaml` |

These presets describe labeled-subset experiments, not necessarily training on all available labels. The original ASC training pipeline is supervised; it does not consume unlabeled cases.

For custom data, use `--config` with a dataset YAML containing at least `nclass`, `batch_size`, `lr` and `val_patch_size`. Set `spacing` in D/H/W order and `labelnum` to match the actual labeled subset. See [FLARE20 configuration](configs/flare/flare20.yaml) as an example. The original HDF5 pipeline assumes a common preprocessed spacing; it does not read arbitrary patient-specific native affines.

### Recommended FLARE geometry

The FLARE20 preset uses approximately `(2.5, 1.255, 1.255)` mm spacing. A non-cubic voxel patch therefore covers an approximately cubic physical region.

| Input | D × H × W | Nominal physical FOV (mm) | Voxels / local |
| :--- | :--- | :--- | ---: |
| Local | 64 × 128 × 128 | 160 × 161 × 161 | 1.00× |
| Small context | 80 × 160 × 160 | 200 × 201 × 201 | 1.95× |
| Medium context | 96 × 192 × 192 | 240 × 241 × 241 | 3.38× |
| Large context | 112 × 224 × 224 | 280 × 281 × 281 | 5.36× |

Nominal FOV includes any padding; valid anatomical coverage may be smaller. The default cubic context settings are not recommended for thin FLARE volumes. For initial mechanism experiments, use a single medium candidate (`96 192 192`), which has an exact center offset of `(16,32,32)` relative to the local patch and aligns naturally with stride 16.

### Field of view and compute

**Figure 1 · Nominal input voxel count (calculated, not measured runtime).**

```mermaid
xychart-beta
    title "Input size relative to local ROI"
    x-axis [Local, Small, Medium, Large]
    y-axis "Relative voxel count" 0 --> 6
    bar [1, 1.953, 3.375, 5.359]
```

The larger candidates use 1.95×, 3.38× and 5.36× as many input voxels as the local patch. With stride 16, the bottleneck grid and number of spatial tokens also grow:

| Input | Bottleneck grid | Tokens | Full self-attention token pairs | Local-to-context token pairs |
| :--- | :--- | ---: | ---: | ---: |
| Local | 4 × 8 × 8 | 256 | 65,536 | 65,536 |
| Small | 5 × 10 × 10 | 500 | 250,000 | 128,000 |
| Medium | 6 × 12 × 12 | 864 | 746,496 | 221,184 |
| Large | 7 × 14 × 14 | 1,372 | 1,882,384 | 351,232 |

**Figure 2 · Attention interaction scaling (analytical).** The two curves compare self-attention over the entire context with cross-attention from 256 local queries. Units are thousands of token pairs. At each context size, the higher curve is self-attention and the lower curve is cross-attention (the curves coincide at Local).

```mermaid
xychart-beta
    title "Attention interaction scaling"
    x-axis [Local, Small, Medium, Large]
    y-axis "Token pairs (thousands)" 0 --> 2000
    line [65.536, 250, 746.496, 1882.384]
    line [65.536, 128, 221.184, 351.232]
```

This is a comparison of interaction counts, not total model FLOPs, peak memory or GPU latency. The cross-attention curve describes a proposed comparison; it is not the default V1 model.

**Figure 3 · Context acquisition cost proxy (analytical).** For the medium context, the normalized input-voxel workload is `1 + 3.375 r`, where `r` is the fraction of local windows that invoke the context encoder. A 2× downsampled context in each spatial axis has `3.375 / 8` times the local input voxels before stride padding.

```mermaid
xychart-beta
    title "Context invocation rate vs. voxel workload"
    x-axis "Context invocation rate (%)" [0, 25, 50, 75, 100]
    y-axis "Relative input voxels" 0 --> 5
    line [1, 1.844, 2.688, 3.531, 4.375]
    line [1, 1.105, 1.211, 1.316, 1.422]
```

| Invocation rate | Native medium context | 2× downsampled medium context |
| ---: | ---: | ---: |
| 0% | 1.000× | 1.000× |
| 25% | 1.844× | 1.105× |
| 50% | 2.688× | 1.211× |
| 75% | 3.531× | 1.316× |
| 100% | 4.375× | 1.422× |

The upper curve is native-resolution context and the lower curve is downsampled context. These workload estimates exclude padding, the second decoder pass, attention, transfers, caching and router overhead. They are not speedup claims; the low-resolution candidate must be trained and evaluated before claiming an accuracy–cost benefit.


### Train a baseline

Replace `/path/to/dataset` with the real dataset directory. All commands are run from the repository root. Use `--device cpu` only for short debugging runs.

```bash
python methods/asc_unet.py --cli_dataset FLARE20 --base_dir /path/to/dataset --variant M0_original_unet --device cuda:0 --local_shape 64 128 128 --stages A:25 --val_window_batch 1 --exp flare20_m0 --resume 0
```

### Train a fixed-context model

```bash
python methods/asc_unet.py --cli_dataset FLARE20 --base_dir /path/to/dataset --variant M3_gated_context --device cuda:0 --local_shape 64 128 128 --context_shapes 96 192 192 --stages A:25,B:25 --val_window_batch 1 --exp flare20_m3 --resume 0
```

### Train the gain-routed model

```bash
python methods/asc_unet.py --cli_dataset FLARE20 --base_dir /path/to/dataset --variant M6_gain_routed --device cuda:0 --local_shape 64 128 128 --context_shapes 80 160 160 96 192 192 112 224 224 --stages A:25,B:25,C:5 --val_window_batch 1 --exp flare20_m6 --resume 0
```

For a quick GPU smoke test, shorten the M6 command with `--stages A:1,B:1,C:1 --max_iters_per_epoch 1 --max_train_cases 4 --max_val_cases 1`. Use a distinct experiment name for each run. Default output is under `runs/asc_unet/`. The runner saves `stageA_final.pth`, `stageB_final.pth`, `stageC_final.pth` as applicable, `latest.pth`, `val_stage*.json`, `summary.json` and logs. `--resume 1` resumes an existing run; `--init_from` initializes segmentation modules from an ASC checkpoint, leaving the gain head fresh. `--init_unet` initializes compatible backbone weights from an original U-Net checkpoint. Run `python methods/asc_unet.py --help` to inspect options.

**Training budget:** the standard variant YAMLs use 250 iterations per epoch. A:25 therefore corresponds to 6,250 iterations, not a single pass over 20 cases. The inherited FLARE learning rate is 0.1 with AdamW in the current runner; calibrate it before formal comparisons. No default learning rate or cost weight has been established as optimal.

## Model variants

The nine original configurations are provided in [`configs/asc_unet/`](configs/asc_unet/). All use the same U-Net family.

| ID | Configuration | Context mixer / fusion | Inference policy | Default stages |
| :--- | :--- | :--- | :--- | :--- |
| M0 | `M0_original_unet` | None; fixed stride-compatible input | Local | A |
| M1 | `M1_dynamic_shape_unet` | None; dynamic shapes | Local | A |
| M2 | `M2_shared_context` | Identity / additive | Fixed largest | A,B |
| M3 | `M3_gated_context` | Identity / gated residual | Fixed largest | A,B |
| M4 | `M4_token_context` | Global self-attention / gated residual | Fixed | A,B |
| M4b | `M4b_cnn_mixer` | Large-kernel CNN / gated residual | Fixed | A,B |
| M5 | `M5_entropy_routed` | Identity / gated residual | Entropy | A,B |
| M6 | `M6_gain_routed` | Identity / gated residual | Learned gain | A,B,C |
| M7 | `M7_oracle` | Identity / gated residual | GT-based oracle | None |

> **M7 caveat:** the original entry point performs validation inside the training-stage loop. Starting M7 with all stages set to zero produces an empty summary, even when weights are loaded. Use `oracle_volume_evaluate()` programmatically or the optional independent evaluation extension below. Do not train a dummy stage to obtain an oracle result.

## Python API

```python
import torch
from models.asc_unet import ASCUNet3D

model = ASCUNet3D(num_classes=14, enable_context=False)
x = torch.randn(1, 1, 32, 64, 64)
logits = model(x)  # [1, 14, 32, 64, 64]
```

The full model provides three entry points:

| API | Purpose |
| :--- | :--- |
| `forward(x)` | Local U-Net prediction |
| `forward_candidates(...)` | Supervised candidate predictions and offline analysis |
| `predict_adaptive(...)` | Label-free, lazy context selection and inference |

See [`scripts/asc_unet_example.py`](scripts/asc_unet_example.py) for the complete example with spatial metadata and a context provider. The core implementation is in [`models/asc_unet/asc_unet.py`](models/asc_unet/asc_unet.py).

## Experimental roadmap

The following is a **proposed research protocol**, not a table of achieved results. The goal is to isolate the contribution of visual information before optimizing dynamic routing.

```mermaid
flowchart TD
    P0[Calibrate local baseline and evaluation] --> P1[Local vs large patch vs fixed ASC]
    P1 --> Q{Additional context useful?}
    Q -->|No or inconclusive| S[Check cue visibility and semantic transmission]
    S --> P1
    Q -->|Yes| T[Separate training and inference benefits]
    T --> P2[Compare global semantic mixers and low-resolution preview]
    P2 --> P3[Build held-out context gain matrix]
    P3 --> R{Budget-matched oracle has headroom?}
    R -->|No| F[Prefer simpler fixed or training-only context]
    R -->|Yes| G[Learn and evaluate context routing]
    classDef decision fill:#fff0d9,stroke:#b98a41,color:#523610
    classDef result fill:#e2f1e9,stroke:#4e9377,color:#183e30
    class Q,R decision
    class F,G result
```

### 1. Establish a trustworthy baseline

Run a long local U-Net training trajectory with checkpoints at 6,250, 18,750 and 37,500 iterations. Compare AdamW learning rates of 0.1, 0.01 and 0.001 in a short preliminary experiment. If using independent short runs, match their learning-rate schedules rather than equating intermediate long-run checkpoints with fully scheduled short runs.

**Figure 4 · Baseline training budget (calculated).**

```mermaid
xychart-beta
    title "Local training iterations"
    x-axis ["A:25", "A:75", "A:150"]
    y-axis "Iterations (thousands)" 0 --> 40
    bar [6.25, 18.75, 37.5]
```

| Schedule | Iterations | Estimated pure training GPU-hours |
| :--- | ---: | ---: |
| A:25 | 6,250 | 1.39–1.65 |
| A:75 | 18,750 | 4.17–4.95 |
| A:150 | 37,500 | 8.33–9.90 |

Estimated using the previously reported 0.8–0.95 seconds per iteration on an RTX 4090. This is not a benchmark of each variant; validation and checkpoint overhead are excluded.

### Training dynamics to measure

**Figure 5 · Learning dynamics (schematic only).** The two example curves represent a possible training-fit trajectory (upper) and a held-out performance trajectory (lower). Values are invented normalized indices solely to illustrate a diagnostic plot; they are **not Dice scores or experimental observations**.

```mermaid
xychart-beta
    title "Illustration: training fit vs. generalization"
    x-axis "Checkpoint (k iterations; categorical)" ["1", "3", "6.25", "12.5", "18.75", "25", "37.5"]
    y-axis "Illustrative index" 0 --> 1
    line [0.35, 0.60, 0.78, 0.88, 0.94, 0.97, 0.99]
    line [0.25, 0.43, 0.58, 0.69, 0.73, 0.74, 0.73]
```

The actual experiment must plot measured train/validation Dice, loss, per-organ scores and held-out context gain at the same checkpoints. A growing fit–generalization gap is a hypothesis to investigate, not an expected result to enforce.


### 2. Isolate the value of context

| Experiment | Training observation | Evaluation observation | Question |
| :--- | :--- | :--- | :--- |
| Local U-Net | Local | Local | Reference |
| Large inference | Local | Large, center output | Is extra FOV sufficient at inference? |
| Large-center U-Net | Large; center labels | Large, center output | Does simple large-input training suffice? |
| Large-full U-Net | Large; full labels | Large, center output | Stronger baseline with extra supervision |
| ASC fixed | Local + context | Local + context | Does context fusion add value? |
| ASC local path | Local + context | Local | Does multi-context training improve representations? |
| Same-information ASC | Local + masked exterior | Local + masked exterior | Control for additional modules and repeated computation |

Match labeled patients, initialization, sampled local ROIs and segmentation optimization steps; also report a separate compute-matched comparison. Use the same full-volume sliding-window grid and metric convention. The full-label large-patch baseline receives more supervised voxels and must be identified as such.

For a trained ASC checkpoint, separate the observed accuracy difference as

$$
D_{\mathrm{ASC,context}}-D_{\mathrm{baseline}}
=\underbrace{D_{\mathrm{ASC,local}}-D_{\mathrm{baseline}}}_{\text{training-associated difference}}
+\underbrace{D_{\mathrm{ASC,context}}-D_{\mathrm{ASC,local}}}_{\text{inference context difference}}.
$$

The first term is not by itself proof of improved representations; matched training controls are required.

**Figure 6 · Separating training and inference mechanisms (experimental design).**

```mermaid
flowchart LR
    L[Local-only training] --> B[Local evaluation]
    M[Multi-context training] --> T[Local evaluation]
    M --> I[Context evaluation]
    B --> X[Training-associated difference]
    T --> X
    T --> Y[Inference-associated difference]
    I --> Y
    classDef input fill:#e7f2f8,stroke:#5688a5,color:#183649
    classDef output fill:#e2f1e9,stroke:#4e9377,color:#183e30
    class L,M input
    class X,Y output
```

All three endpoints use the same evaluation ROI, patient split and full-volume aggregation. The multi-context endpoints use one checkpoint with and without context at inference.


### 3. Test semantic transmission

```mermaid
flowchart LR
    subgraph A[Original aligned fusion]
      A1[Full context tokens] --> A2[Optional global mixer]
      A2 --> A3[Center-aligned tokens]
      A3 --> A4[Local fusion]
    end
    subgraph B[Experimental cross-attention]
      B1[Local queries] --> B3[Cross-attention]
      B2[All valid context keys and values] --> B3
      B3 --> B4[Enriched local tokens]
    end
    classDef module fill:#eee9f7,stroke:#8873ae,color:#30214e
    class A2,A4,B3,B4 module
```

The default identity mixer relies on convolutional propagation before center alignment. Compare identity, large-kernel CNN, global self-attention, direct local-to-context cross-attention and multi-scale context tokens. The latter two belong to the optional extension, not the original M0–M7 architecture.

Use online-generated synthetic data with local-sufficient and context-dependent examples. Ensure every intended remote cue is visible inside the actual candidate crop; compare counterfactual pairs whose local voxels are identical but whose remote class cue changes. Measure object-class accuracy, counterfactual response and variation across independent training seeds. For medical images, preserve the local ROI while masking or shuffling the exterior. Interpret changes with caution because perturbations can be out of distribution.

### 4. Evaluate adaptive compute

First establish candidate gain heterogeneity and oracle headroom on held-out patients. Then compare policies with the same candidate segmentation checkpoint:

| Policy | Information available when routing |
| :--- | :--- |
| Local / fixed context | No learned decision |
| Random | Random selection at a matched budget |
| Entropy / confidence | Local prediction statistics |
| Learned gain | Local features and candidate geometry |
| Preview-conditioned gain (future) | Local and inexpensive global evidence |
| GT oracle | Ground truth, analysis only |

Report full-volume Dice against actual context invocation count, measured latency and memory. A CE-gain oracle is an upper bound for its own additive objective under the specified budget, not necessarily a Dice upper bound. Random routing is a baseline, not a guaranteed lower bound.

The theoretically optimal local-only gain predictor under squared error estimates the conditional mean `E[G | X₀]`, not the exact realized gain of an unseen context. This motivates comparing mean regression, robust regression and direct utility learning, and adding low-cost preview information only if supported by experiments.

**Figure 7 · Routing utility (worked mathematical example).** Consider an illustrative candidate with predicted gain `0.06` and normalized incremental cost `3`. The free action has utility zero. As the cost penalty increases, the candidate is rejected once its utility becomes non-positive. These are example inputs to the decision rule, not fitted parameters or observed gains.

```mermaid
xychart-beta
    title "Cost penalty and context utility"
    x-axis "Cost penalty" ["0", "0.005", "0.01", "0.015", "0.02", "0.025", "0.03"]
    y-axis "Utility" -0.04 --> 0.08
    line [0.06, 0.045, 0.03, 0.015, 0, -0.015, -0.03]
    line [0, 0, 0, 0, 0, 0, 0]
```

The sloped line is context utility; the horizontal line is local-only utility. The crossover is at `lambda = 0.02`, where the lower-cost local action wins a tie.

**Figure 8 · Accuracy–compute reporting format (schematic only).** The curves below are invented normalized performance indices, not measured Dice, latency or claims of method ranking. They illustrate why all policies must be compared at the same budget rather than at an arbitrary threshold.

```mermaid
xychart-beta
    title "Illustration: budget-matched policy comparison"
    x-axis "Relative compute budget" ["1.0", "1.5", "2.0", "2.5", "3.0"]
    y-axis "Illustrative performance index" 0 --> 1
    line [0.45, 0.66, 0.78, 0.84, 0.88]
    line [0.45, 0.58, 0.69, 0.75, 0.81]
    line [0.45, 0.49, 0.55, 0.62, 0.68]
```

The example shows high-, medium- and low-performing hypothetical policies. In a real figure, replace these curves with measured local, fixed, random, entropy, learned and oracle policy points; show uncertainty across patients and seeds. A GT-based CE oracle must not be assumed to dominate every policy on Dice.


## Optional research extension

The companion **ASC-U-Net Research Overlay** is a separate additive code package based on commit [`3462012`](https://github.com/stap1e/ASC-UNet/commit/34620124048ea895c1b7f5a8a7a787752829b9fa). It is **not required** for the original quick start. If the extension has been supplied separately, merge its folders into the repository root without overwriting the original training pipeline. Check that `methods/train_asc_research.py` exists before using the following commands. See its `README_RESEARCH_ZH.md` for the full protocol and limitations.

| Extension file | Function |
| :--- | :--- |
| `models/asc_unet/research_context.py` | Cross-attention, multi-scale tokens, exterior interventions |
| `experiments/asc_unet/research_core.py` | Matched local/large/ASC models and low-resolution preview |
| `methods/train_asc_research.py` | Matched supervised training and backbone initialization |
| `methods/evaluate_asc_research.py` | Independent evaluation, CPU streaming accumulation, single-candidate budget replay |
| `experiments/asc_unet/online_toy.py` | Online synthetic and paired counterfactual samples |
| `methods/train_asc_toy.py` | Synthetic context learning experiments |
| `experiments/asc_unet/compare_runs.py` | Patient-paired bootstrap comparisons |
| `tests/test_asc_research_overlay.py` | Focused extension unit tests |

Example extension smoke test (CUDA required unless `--device cpu` is selected):

```bash
python methods/train_asc_toy.py --architecture cross --device cpu --steps 2 --eval_cases 4 --out runs/research/toy_smoke
```

Example matched local training (initial learning rate is a candidate, not a validated optimum):

```bash
python methods/train_asc_research.py --base_dir /path/to/dataset --variant configs/asc_unet/M0_original_unet.yaml --architecture local --steps 6250 --lr 0.001 --batch 1 --accumulate 4 --amp --out runs/research/local
```

Independent evaluation of that checkpoint:

```bash
python methods/evaluate_asc_research.py --base_dir /path/to/dataset --checkpoint runs/research/local/step_6250.pth --policies local large --context_shape 96 192 192 --out runs/research/eval_local
```

For an existing trained ASC Stage-B checkpoint, run `--policies local fixed random entropy oracle --budgets .25 .5 .75 1 --export_gains` with the evaluation entry point and a new output directory. Add `learned` only if a trained Stage-C gain head is available. The extension currently performs **single-candidate, per-case budget replay**, not full multi-candidate online routing; replay timing is not deployment latency. Extension checkpoints and original staged checkpoints have distinct training protocols. Compare methods within a matched protocol.

### Progressive context acquisition (proposed next step)

```mermaid
flowchart TD
    V[Original volume] --> L[High-resolution local ROI]
    V --> P[Low-resolution global preview]
    L --> F[Local-global semantic fusion]
    P --> F
    F --> R{Need finer context?}
    R -->|No| O[Local high-resolution output]
    R -->|Yes| C[Acquire detailed context]
    C --> O
    classDef decision fill:#fff0d9,stroke:#b98a41,color:#523610
    classDef result fill:#e2f1e9,stroke:#4e9377,color:#183e30
    class R decision
    class O result
```

This diagram is a research proposal. The optional extension implements a low-resolution **candidate** preview, not whole-volume cached encoding or the full progressive policy. Those features require further implementation and evaluation.

## Reported development evidence

The following observations come from earlier development runs and source documentation. They are not independently reproduced results from the standalone GitHub checkout.

| Check | Reported observation |
| :--- | :--- |
| Original CPU unit tests | 200 passed in the upstream development environment |
| Original GPU tests | 6 passed |
| FLARE supervised pipeline | A/B/C and all nine original variants exercised in short smoke tests; the independent M7 entry point remains incomplete |
| M6 FLARE memory | Approximately 17.8 GB training and 21.1 GB validation peak in one reported RTX 4090 smoke run |
| Synthetic nearby slab cue | 9/16 runs learned useful context transmission |
| Synthetic distant sphere cue | 0/4 successful runs |
| End-to-end synthetic gain predictor | Failed to reliably distinguish context-dependent and self-sufficient ROIs |
| Formal medical segmentation gain | Not established |

### Development results at a glance

**Figure 9 · Synthetic context transmission (reported development results).** The sample sizes differ and are small; these are descriptive observations, not significance tests or comparable benchmark scores. The original observations are recorded in [`synthetic.py`](models/asc_unet/synthetic.py).

```mermaid
xychart-beta
    title "Runs learning useful cue transmission"
    x-axis ["Nearby slab (n=16)", "Distant sphere (n=4)"]
    y-axis "Successful runs (%)" 0 --> 100
    bar [56.25, 0]
```

| Synthetic cue | Successful / total | Observed success rate |
| :--- | ---: | ---: |
| Nearby slab | 9 / 16 | 56.25% |
| Distant sphere | 0 / 4 | 0% |

The sphere experiment may be confounded by cue visibility in the actual context crop. These results motivate the semantic-transmission experiments rather than establish a general failure rate.

**Figure 10 · GPU memory in one FLARE smoke run (reported).** The 24 GB line is the nominal RTX 4090 capacity, not a measured allocation limit.

```mermaid
xychart-beta
    title "Peak GPU memory in reported FLARE smoke run"
    x-axis [Training, Validation]
    y-axis "Reported memory (GB)" 0 --> 25
    bar [17.8, 21.1]
    line [24, 24]
```

| Phase | Reported peak | Nominal device capacity |
| :--- | ---: | ---: |
| Training | 17.8 GB | 24 GB |
| Validation | 21.1 GB | 24 GB |

The validation path can retain several candidate probability maps. Streaming accumulation and smaller validation chunks should be evaluated separately. These memory values are from one previously reported run and have not been reproduced in the standalone checkout.


The sphere result may be confounded by whether the marker was actually visible in the sampled context. The current gain predictor also suffers from near-zero in-sample gains and sparse or skewed gains on held-out cases. These failures motivate the roadmap above rather than establish a positive performance claim. No fabricated Dice scores are reported as results. The explicitly labeled schematic plots in the experimental roadmap are illustrative only.

The companion extension passed syntax checks and three focused CPU tests in its development environment; full integration and real-data GPU tests were not completed when it was packaged. For chart rendering syntax, see the [Mermaid XY chart documentation](https://mermaid.js.org/syntax/xyChart.html).

## Repository layout

```text
ASC-UNet/
├── configs/
│   ├── asc_unet/                  # M0–M7 and M4b
│   ├── flare/                     # FLARE data presets
│   └── amos/                      # AMOS data presets
├── methods/
│   └── asc_unet.py                # original staged training entry point
├── models/asc_unet/
│   ├── asc_unet.py                # main model and conditional inference
│   ├── dynamic_encoder.py
│   ├── dynamic_decoder.py
│   ├── context_encoder.py         # semantic mixers
│   ├── context_fusion.py
│   ├── context_gain.py
│   ├── context_router.py
│   ├── context_provider.py
│   ├── spatial_metadata.py
│   ├── spatial_alignment.py
│   ├── nested_context_sampler.py
│   ├── dynamic_token_attention.py
│   ├── losses.py
│   ├── training.py
│   ├── inference.py
│   └── synthetic.py
├── scripts/
│   └── asc_unet_example.py
├── utils/
│   └── standalone.py
├── requirements.txt
└── README.md
```

The tree shows the main original modules rather than every repository file. Research-extension files are listed separately above.

## Limitations

- **Evaluation parity:** original local and adaptive analyses use different absent-class Dice conventions. Compare them using a unified aggregation, ignore-index handling and window grid; report absent-organ false positives separately. Keep calibration patients separate from final test patients.
- **Memory:** original oracle analysis accumulates multiple window probability tensors until volume blending. Smaller validation batches reduce forward-pass peaks but do not eliminate accumulation. The optional extension provides CPU streaming evaluation.
- **Gain supervision:** the default Stage C uses training patients (`gain_holdout_cases: 0`). True held-out targets require patients never used in segmentation training, including any checkpoint initialization. Cross-fitting is not implemented in the original runner.
- **Geometry:** variable input shape does not imply native patient-resolution support. The current data loader uses configured spacing. Window attention, general sequence packing and region-level routing are not implemented in the original model.
- **Efficiency:** relative voxel counts and estimated MACs are proxies. Actual full-volume latency must include crop extraction, data transfers, repeated decoding and policy overhead.
- **Research scope:** current ASC training is supervised. Initialization from a FixMatch checkpoint is a supervised fine-tuning experiment, not a semi-supervised ASC implementation. Clinical use, external generalization and state-of-the-art performance have not been established.

## Related work

- Çiçek et al., *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation*, MICCAI 2016.
- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods 2021.
- Dehghani et al., *Patch n' Pack: NaViT, a Vision Transformer for Any Aspect Ratio and Resolution*, NeurIPS 2023.

ASC-U-Net is inspired by variable-shape visual processing and global–local segmentation, but does not claim to reproduce NaViT's sequence-packing algorithm. No publication, DOI, license or benchmark ranking is asserted here beyond the available project evidence.

---

<div align="center">
<sub>ASC-U-Net · An experimental framework for studying visual context in volumetric segmentation</sub>
</div>
