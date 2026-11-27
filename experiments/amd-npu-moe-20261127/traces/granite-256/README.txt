Granite 256-token prefill count-to-range validation, 27 November 2026

Platform and runtime: same as ../trace-detail. Ryzen 7 8700G XDNA1,
four CPU threads, one AIE compute core, no slotting mitigation.
All 24 layers' expert projections execute via the NPU.
The neutral geography text from the 51-token experiment is repeated and
truncated to exactly 256 tokens. input.json retains exact IDs and decoded text.

A warmup completes before the independent monitor starts. A single fresh
256-token prefill is captured. The timer includes CPU work and NPU calls.
Raw samples retain only this owned process's contexts.

Method:
Use owned-workload expert timing markers for identity and interval alignment.
Count independently observed completions per context in these intervals.
The two projections each perform one fixed 32-row command per input block.
For b commands in either context (2*b commands in total):
  b=0 -> 0 tokens
  b>0 -> 32*(b-1)+1 through 32*b tokens
No true token counts are used to calculate the bounds. True counts come
from internal routing markers and are used to validate the intervals.
Skipped experts are identified from internal markers and the known model.
This does not evaluate automatic expert segmentation or identification from
the observer alone, or prompt classification accuracy. The bin mapping is
specific to this kernel/runtime layout. The prompt repeats neutral text.

Results:
Input tokens: 256
Prefill: 3101.630573 ms
Observed command completions: 3782; own workload dispatches: 3782
Queries: 636741; query errors: 0
Nonempty expert executions: 724 / 768 layer-expert positions
Unmatched/ambiguous completion events under marked expert windows: 0
Actual token count contained in the count-derived interval: 768 / 768 positions

Files:
samples.bin.gz: lossless driver trace.
markers.json: owned process's expert/layer/call markers.
input.json: public neutral prompt and tokenizer IDs.
expert_token_ranges.csv: counts, predicted ranges and true counts for all 768 positions.
completion_events.json: observed event intervals aligned to marked experts.
summary.json: validation metrics.
token_ranges.png: first-layer command counts, first-layer intervals and all-layer heatmap.
analyze_bins.py: independent binary decode, interval validation and figure generation.
workload.py, sample_hwctx.c and capture.py: acquisition code.
prefill.json, ready.json and sampler.log: run records.
