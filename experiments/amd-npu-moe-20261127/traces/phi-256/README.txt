Phi 256-token prefill command-count validation, 27 November 2026

Phi-mini-MoE-instruct-Q4_K_M.gguf from gabriellarson/Phi-mini-MoE-instruct-GGUF,
revision 2e34b40aac8bb6407b69ab55c55eca4dc5b5f83c.
GGUF SHA256 4cefb2a4e727322509dac921ee68735ecd4b3546ef28b4366ddab0efdeda1f42.
Uses the November 26 llama.cpp adapter at upstream commit
0e4e925e8fa3d784b39f450050511576a0c8869b on Ryzen 7 8700G XDNA1.
See ../../../runtime for weight conversion details.
The adapters unpack each layer's expert weights into BF16. One AIE compute
core executes the gate, up and down matrix products. Other operations run on CPU.

All three projections use 32-row blocks.
Context 1: gate and up, K=4096 N=960, two separate sets of b commands.
Context 2: down, K=960 N=4096, b commands.
For b = ceil(L/32), total kernels = 3*b.
Thus zero commands -> zero tokens; 3 commands -> 1-32 tokens;
6 -> 33-64; 9 -> 65-96, etc. This concerns this implementation.

Capture uses one warmup followed by a fresh 256-token prefill of the repeated
neutral geography prompt in runner.cpp. No slotting mitigation is enabled.
The independent sampler retains only the owned process's PID. Internal timing
markers supply expert identity and windows. Counts come from observed completion
increments and true routed-token counts are used only for validation.
No autonomous expert segmentation, identity recovery, or prompt classifier
is evaluated. Timing markers introduce measurement overhead.

llama.cpp outputs logits only for the last input position. Its Phi graph
selects that position before the final FFN (phi3.cpp lines 119-122 at this commit).
Consequently layers 0-30 each have 256*2 assignments. The layer 31 FFN has
one position and 2 assignments. The prefill still covers 256 input tokens.

Observed 2211 completions = 737 gate + 737 up + 737 down.
737+737=1474 on context 1 and 737 on context 2.
Observed 1197164 queries, zero query errors, 441 nonempty expert executions.
All 512 layer-expert positions' actual counts fall within the range calculated
from the observed command budget after marker alignment. The 71 zero-count
positions use known identities from the marked workload.

Acquisition:
runner.cpp adds callbacks around the measured prefill in the existing runner.
Compile runner.so against the November 26 patched llama.cpp library.
capture.py runs workload.py in npu / 4 threads / slot 0 mode and coordinates
the sampler after the warmup. The runner and script live in
/mnt/lexar-ssd/tianhong/slotted-perf-nov26/phi-256-20261127 on the measured node.
Raw capture: samples.bin.gz
Markers: markers.json
Recorded interval: prefill.json
Validation and figure generation: analyze_bins.py
Results: summary.json, expert_token_ranges.csv, token_ranges.png
