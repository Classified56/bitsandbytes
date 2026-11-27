# AMD NPU MoE experiments

Results completed on **27 November 2026** for Granite and Phi. All aggregate numerical results are shown below. [FINAL_RESULTS.txt](FINAL_RESULTS.txt) provides the same results as compact text tables; the experiment directories contain code, prompts, observations, classifier checkpoints and figures.

[📊 Classification](#classification-results) · [🔎 NPU traces](#trace-results) · [🛡️ Mitigation](#mitigation-results) · [🧪 Reproduction](#reproduction)

<a id="classification-results"></a>

## 📊 Prompt classification

These experiments compare **exact expert token counts** with **ideal kernel counts calculated from routing ground truth**. They assume known expert identities and boundaries. All inputs contain **256 tokens per model**. Top-1 accuracy is the mean ± sample SD over five training seeds using a 64-unit MLP. The SD describes seed variation on one fixed split.

| Dataset | Classes | Samples | Train / validation / test | Chance | Runtime |
| --- | --- | --- | --- | --- | --- |
| Synthetic medical topics | 8 | 160 | 96 / 32 / 32 | 12.50% | CPU; Phi Q4_K_M |
| Natural MedQuAD subset | 20 | 160 | 80 / 40 / 40 | 5.00% | GPU BF16; exploratory |
| Natural MedQuAD subset | 50 | 400 | 200 / 100 / 100 | 2.00% | GPU BF16; exploratory |
| Natural MedQuAD | 100 | 800 | 400 / 200 / 200 | 1.00% | GPU BF16; primary cohort |
| Controlled medical templates | 32 | 640 | 384 / 128 / 128 | 3.125% | GPU BF16; validation-selected task |

### Synthetic medical topics

| Model | Exact token counts | Ideal kernel counts | Drop (pp) |
| --- | --- | --- | --- |
| Granite | 100.00 ± 0.00% | 96.25 ± 4.07% | 3.75 |
| Phi | 100.00 ± 0.00% | 83.75 ± 3.42% | 16.25 |

![Eight-class synthetic prompt classification](classification/synthetic/ground-truth/classification.png)

Template identities are disjoint across splits. This pilot has four held-out samples per class. [Dataset, code and protocol](classification/synthetic/README.txt).

### Natural MedQuAD questions

| Model | Classes | Exact token counts | Ideal kernel counts | Drop (pp) |
| --- | --- | --- | --- | --- |
| Granite | 20 | 35.00 ± 3.54% | 23.00 ± 1.12% | 12.00 |
| Granite | 50 | 17.80 ± 0.45% | 14.80 ± 2.17% | 3.00 |
| Granite | 100 | 13.70 ± 0.57% | 10.20 ± 1.68% | 3.50 |
| Phi | 20 | 24.50 ± 4.47% | 15.00 ± 3.95% | 9.50 |
| Phi | 50 | 12.60 ± 2.30% | 9.40 ± 2.61% | 3.20 |
| Phi | 100 | 8.80 ± 1.35% | 6.90 ± 1.75% | 1.90 |

![Natural medical-question classification across class counts](classification/natural/classification_by_classes.png)

The primary cohort uses 100 classes with **4 training, 2 validation and 2 test questions per class**. The 20/50-class results are nested exploratory subsets added after the primary result. Questions and exact tokenized input prefixes are disjoint across splits. Both models use official BF16 checkpoints and process all positions in every FFN. These conditions differ from the synthetic Phi Q4_K_M pilot. [Dataset and methods](classification/natural/README.txt).

### Controlled medical templates

| Model | Exact token counts | Ideal kernel counts | Drop (pp) |
| --- | --- | --- | --- |
| Granite | 92.97 ± 1.46% | 40.62 ± 4.45% | 52.34 |
| Phi | 87.34 ± 3.00% | 31.25 ± 1.83% | 56.09 |

![Held-out controlled medical-template classification](classification/controlled/classification.png)

The selected task has **32 classes and 640 prompts**, with **12/4/4 prompts per class**. Its inputs use topic names, authored templates and neutral continuation, with **zero source-reference words**. Template and source-question memberships are disjoint across splits. The shared configuration was chosen using validation exact-load accuracy near 90%, then evaluated on a previously uncollected held-out test split. [Selection record and complete methods](classification/controlled/README.txt).

### Full validation calibration grid

| Reference words | Classes | Granite validation | Phi validation | Selection |
| --- | --- | --- | --- | --- |
| 0 | 32 | 90.36% | 88.54% | Selected |
| 0 | 64 | 82.03% | 69.53% |  |
| 0 | 100 | 79.58% | 59.50% |  |
| 16 | 32 | 77.60% | 65.89% |  |
| 16 | 64 | 68.10% | 53.26% |  |
| 16 | 100 | 58.25% | 40.42% |  |
| 64 | 32 | 41.67% | 34.90% |  |
| 64 | 64 | 33.85% | 25.39% |  |
| 64 | 100 | 24.67% | 19.25% |  |

![Validation-only calibration grid for both models](figures/calibration-grid.png)

The selection objective minimizes mean absolute distance from 90% across the two models, using classifier seeds 0–2. Ideal-kernel accuracy and test results were excluded from configuration selection. Final held-out results use seeds 0–4. The natural-question and controlled-template tasks have different distributions and training sample counts.

<a id="trace-results"></a>

## 🔎 NPU traces

The measured AMD host is a **Ryzen 7 8700G / XDNA1**, with **four host threads and one AIE compute core**. A separate process samples driver hardware-context counters for the owned workload PID. Expert matmuls execute on the NPU; routing, attention and other operations remain on the CPU.

| Capture | Input tokens | Prefill (ms) | Commands | Queries | Query rate (kHz) | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| [Granite activity 51](traces/granite-51-activity) | 51 | 1,339.327 | 1,474 | 461,284 | 99.83 | 0 |
| [Granite detail 51](traces/granite-51-detail) | 51 | 1,345.948 | 1,474 | 461,313 | 99.91 | 0 |
| [Granite 256](traces/granite-256) | 256 | 3,101.631 | 3,782 | 636,741 | 99.89 | 0 |
| [Phi 256](traces/phi-256) | 256 | 8,912.479 | 2,211 | 1,197,164 | 99.91 | 0 |

![Granite prefill activity observed by an independent process](traces/granite-51-activity/timeline.png)

Context allocation persists during idle intervals. Counter increments reveal command progress. Driver counters do not directly provide matrix dimensions or pure compute-cycle timing.

### Layer and expert alignment

![Granite layer and expert activity aligned to workload markers](traces/granite-51-detail/detail.png)

The layer/expert labels and exact token loads in these plots come from **internal timing markers**. All 1,474 observed completion increments in this detailed capture align with individual owned kernel calls. Automatic layer/expert identification from the observer alone has not been evaluated.

### Per-kernel timing

| Context | Projection | Commands | Counter submit→complete (µs) | API call (µs) | Observation window (µs) |
| --- | --- | --- | --- | --- | --- |
| 1 | gate/up | 737 | 490.029 | 815.976 | 11.500 |
| 2 | down | 737 | 290.021 | 597.121 | 11.500 |

Values are medians from the 51-token detailed capture. API calls include copying and synchronization. [All 1,474 kernel timing records](traces/granite-51-detail/kernel_times.csv).

### First-layer kernel timings

| Expert | gate/up (µs) | down (µs) | Actual tokens |
| --- | --- | --- | --- |
| 0 | 550.3 | 340.3 | 18 |
| 1 | 540.4 | 300.0 | 2 |
| 2 | 510.2 | 280.1 | 11 |
| 3 | 499.9 | 290.0 | 28 |
| 4 | 509.9 | 280.0 | 12 |
| 5 | 509.6 | 280.1 | 2 |
| 6 | 499.6 | 289.9 | 10 |
| 7 | 499.7 | 290.0 | 14 |
| 8 | 509.8 | 289.9 | 4 |
| 9 | 510.1 | 280.1 | 5 |
| 10 | 509.8 | 279.9 | 22 |
| 11 | 500.4 | 280.0 | 6 |
| 12 | 509.8 | 289.9 | 14 |
| 13 | 500.2 | 279.9 | 12 |
| 14 | 500.0 | 270.2 | 13 |
| 15 | 510.1 | 280.0 | 6 |
| 16 | 499.9 | 280.1 | 18 |
| 17 | 519.8 | 290.0 | 8 |
| 18 | 510.0 | 280.0 | 7 |
| 19 | 500.0 | 290.0 | 14 |
| 20 | — | — | 0 |
| 21 | 510.0 | 290.0 | 15 |
| 22 | 510.0 | 290.0 | 21 |
| 23 | 510.0 | 280.0 | 23 |
| 24 | 500.0 | 290.0 | 16 |
| 25 | 500.0 | 290.0 | 12 |
| 26 | 500.0 | 280.0 | 7 |
| 27 | 510.0 | 280.0 | 17 |
| 28 | 500.0 | 290.0 | 14 |
| 29 | 510.0 | 290.0 | 23 |
| 30 | 500.0 | 290.0 | 3 |
| 31 | 510.0 | 290.0 | 31 |

This layer has 31 nonempty experts, 62 kernel calls and 408 token assignments (51 tokens × top-8 routing). Every nonempty expert fits in one physical 32-row block.

### Kernel counts bound token loads

Each expert's real tokens are batched into 32-row blocks; the last block is padded. Granite uses **two kernels per block**. The original Phi trace uses **three kernels per block**, because gate and up execute separately.

| Token interval | Granite kernels | Phi kernels | Granite layer-expert positions | Phi layer-expert positions |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 44 | 71 |
| 1–32 | 2 | 3 | 221 | 256 |
| 33–64 | 4 | 6 | 180 | 118 |
| 65–96 | 6 | 9 | 146 | 40 |
| 97–128 | 8 | 12 | 92 | 15 |
| 129–160 | 10 | 15 | 44 | 8 |
| 161–192 | 12 | 18 | 15 | 3 |
| 193–224 | 14 | 21 | 14 | 1 |
| 225–256 | 16 | 24 | 12 | 0 |

| Model | Input tokens | Layer-expert positions | Nonempty positions | Intervals containing true load |
| --- | --- | --- | --- | --- |
| Granite | 256 | 768 | 724 | 768 / 768 |
| Phi | 256 | 512 | 441 | 512 / 512 |

![Granite kernel counts and per-expert token intervals](traces/granite-256/token_ranges.png)

![Phi kernel counts and per-expert token intervals](traces/phi-256/token_ranges.png)

These interval checks use the internally supplied expert identity/windows. The 32-row granularity is specific to this kernel implementation. In native Phi llama.cpp, the final FFN computes only the selected last position; the GPU ground-truth collectors above compute all positions. [Granite per-expert records](traces/granite-256/expert_token_ranges.csv) · [Phi per-expert records](traces/phi-256/expert_token_ranges.csv).

<a id="mitigation-results"></a>

## 🛡️ Mitigation

The same banked/fused BF16 backend is used on both sides of each latency comparison. Phi combines gate/up into one projection in these runs, giving **two kernels per block**. Weight buffers occupy approximately **96 MiB for Granite** and **360 MiB for Phi**, plus scratch buffers.

| Mode | Execution schedule |
| --- | --- |
| baseline | Whole expert batches |
| slots32 | Randomized 32-token segments with tail padding |
| fixed32 | slots32 plus dummy segments to a public fixed per-layer budget |

For a layer with public assignment count A and E experts, the fixed slot budget is **min(A, floor((A + 31E) / 32))**. Dummy segments execute real NPU matmuls; their outputs are discarded. Real routing and reduction order are preserved. Slot order uses fresh operating-system randomness.

### Latency and command budgets

Median of three timed requests after one warmup, from token IDs ready to greedy first token. Model loading, compilation warmup and observer polling are excluded. Added latency is relative to the matched baseline.

| Model | Input tokens | Mode | Latency (ms) | Added latency | Commands |
| --- | --- | --- | --- | --- | --- |
| Granite | 51 | baseline | 1,394.50 | +0.00% | 1,474 |
| Granite | 51 | slots32 | 1,407.76 | +0.95% | 1,474 |
| Granite | 51 | fixed32 | 1,854.49 | +32.99% | 2,064 |
| Granite | 256 | baseline | 3,161.21 | +0.00% | 3,782 |
| Granite | 256 | slots32 | 3,377.37 | +6.84% | 3,782 |
| Granite | 256 | fixed32 | 3,901.98 | +23.43% | 4,560 |
| Phi | 51 | baseline | 8,464.66 | +0.00% | 858 |
| Phi | 51 | slots32 | 8,329.28 | -1.60% | 858 |
| Phi | 51 | fixed32 | 9,086.94 | +7.35% | 1,120 |
| Phi | 256 | baseline | 10,881.61 | +0.00% | 1,474 |
| Phi | 256 | slots32 | 10,891.81 | +0.09% | 1,474 |
| Phi | 256 | fixed32 | 12,551.59 | +15.35% | 1,926 |

![Matched mitigation latency and overhead](figures/mitigation-performance.png)

The small negative slots32 result for Phi-51 is a three-run timing observation. It does not establish a repeatable speedup. Slot randomization retains input-dependent total command counts; fixed32 removes that count variation for a public input length.

### Output correctness

| Check | Result |
| --- | --- |
| Full-logit comparisons against matched baseline | 24 |
| Maximum same-backend logit difference | 0.0 |
| Routing and real output positions | Preserved |

### Independent observer validation

| Model | 256-token input | Baseline commands | Fixed32 commands | Query errors |
| --- | --- | --- | --- | --- |
| Granite | A | 3782 | 4560 | 0 |
| Granite | B | 3812 | 4560 | 0 |
| Phi | A | — | 1926 | 0 |

![Counter sequence comparison for two different Granite inputs](mitigation/command_sequences.png)

Both defended Granite inputs produce **4,560 commands**, **190 per layer**, with identical alternating context sequences. Phi produces **1,926 commands**, with **62 per ordinary layer and 4 in the final FFN**. Every defended completion is individually observed; each Granite baseline has one merged observation batch.

The measured protection covers **command totals and context order**. Host timing gaps, CPU cache access and memory-address observations remain outside the demonstrated protection. **Prompt classification accuracy after mitigation has not been evaluated.** Supplying internal expert identities/windows would expose information beyond this observer transcript. [Implementation and complete records](mitigation/README.txt).

<a id="reproduction"></a>

## 🧪 Reproduction and files

| Location | Contents |
| --- | --- |
| [classification/](classification) | Three task families, frozen prompts, routes, classifiers and predictions |
| [traces/](traces) | Four independent observer captures, timing exports and interval validation |
| [mitigation/](mitigation) | Scheduler, latency repetitions, full logits and two observer-validation captures |
| [runtime/](runtime/README.md) | Pinned shared kernel, configurable environment and Phi build |
| [provenance/](provenance) | Source hashes and original acquisition code |

[Reproduction commands](REPRODUCE.md) · [Verification report](VERIFICATION.json) · [File hashes](SHA256SUMS.json) · [Data attribution and licenses](THIRD_PARTY_NOTICES.md)

To refresh this page from the archived reports, run **python scripts/render_readme.py**. To regenerate the two overview figures, run **python scripts/plot_results.py**. Model checkpoints are obtained separately; included .pt files contain the small learned classifiers.
