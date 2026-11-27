# AMD NPU MoE experiments

This folder collects the Granite and Phi experiments completed on 27 November 2026. [FINAL_RESULTS.txt](FINAL_RESULTS.txt) contains the combined numerical tables. Code, original observations, prompts, classifier checkpoints and figures are included.

| Part | What was measured | Where to start |
|---|---|---|
| Prompt classification | Exact expert loads versus ideal kernel counts | [classification](#prompt-classification) |
| NPU traces | Command progress, timing and token-load ranges | [traces](#npu-traces) |
| Mitigation | Randomized 32-token slots, fixed command budgets and latency | [mitigation](#mitigation) |

## Prompt classification

All classification features come from routing ground truth. Ideal kernel counts are calculated from those loads. These experiments assume known expert identities and boundaries.

| Dataset | Classes | Train / validation / test | Runtime |
|---|---:|---:|---|
| [Synthetic medical topics](classification/synthetic/README.txt) | 8 | 96 / 32 / 32 | CPU; Phi Q4_K_M |
| [Natural MedQuAD](classification/natural/README.txt) | 100 | 400 / 200 / 200 | GPU; official BF16 models |
| [Natural subsets](classification/natural/subsets) | 20 and 50 | See final tables | Exploratory nested subsets |
| [Controlled medical templates](classification/controlled/README.txt) | 32 | 384 / 128 / 128 | GPU; official BF16 models |

The controlled task was selected using validation exact-load accuracy near 90%, followed by held-out testing. Its complete nine-configuration calibration grid and earlier natural-question results are retained. The task definition and model precision differ across these experiments, so their absolute accuracies have different interpretations.

All inputs contain 256 tokens per model. Classification uses a 64-unit MLP and five training seeds. The reported SD describes seed variation on one fixed split.

## NPU traces

The AMD host is a Ryzen 7 8700G with first-generation XDNA. A separate process samples the PID-filtered driver hardware-context counters. The recorded hybrid executes expert matmuls on one AIE compute core, with routing and other model operations on the CPU.

| Capture | Input tokens | Contents |
|---|---:|---|
| [Granite activity](traces/granite-51-activity) | 51 | Initial prefill timeline |
| [Granite detail](traces/granite-51-detail) | 51 | Kernel timings and layer/expert alignment |
| [Granite ranges](traces/granite-256) | 256 | Per-expert counts and 32-token load intervals |
| [Phi ranges](traces/phi-256) | 256 | Separate gate/up/down projection counts and intervals |

Each directory contains the compressed raw trace, workload timestamps, analysis code and figures. Expert identities and windows come from internal timing markers. Count-to-range validation uses those known windows. Command counters report driver progress; they do not directly report matrix dimensions or pure compute cycles.

The 32-row block is a property of this kernel implementation. Granite uses two kernels per block. The original Phi adapter uses three; the mitigation backend fuses gate/up and uses two. Native Phi llama.cpp evaluates only the final output position in the last FFN. The GPU ground-truth collectors evaluate all positions.

## Mitigation

[Mitigation code and records](mitigation/README.txt) compare three modes using the same banked/fused BF16 backend.

| Mode | Schedule |
|---|---|
| baseline | Whole expert batches |
| slots32 | Randomized 32-token segments with tail padding |
| fixed32 | slots32 plus dummy segments to a public fixed layer budget |

All modes preserve routing and restore real outputs before reduction. Fresh operating-system randomness selects the segment order. Exact full-logit comparisons pass across all measured modes.

The independent observer captures verify fixed command counts and alternating projection contexts. Host timing gaps, CPU cache access and memory-address observations remain outside the demonstrated protection. Classification accuracy after mitigation has not been evaluated.

## Reproduce and inspect

See [REPRODUCE.md](REPRODUCE.md) for offline verification and collection commands, and [runtime/README.md](runtime/README.md) for the pinned NPU environment and Phi build.

[SHA256SUMS.json](SHA256SUMS.json) records the published files. [provenance](provenance) records source hashes, excluded cache/intermediate files, and the original acquisition code before publication-side path changes. Language-model checkpoints are obtained separately. Included .pt files contain the small learned classifiers.

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) credits the MedQuAD data and runtime sources.
