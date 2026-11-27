Controlled Granite prefill activity capture, 27 November 2026

Model: ibm-granite/granite-3.1-1b-a400m-instruct.
Revision and benchmark backend: ../.. / amd-prefill-extension-20261126.
51 token neutral geography prompt, batch 1, four CPU threads, no slotting.
All 24 layers' expert projections use real BF16 XDNA1 matrix multiplication.
Attention, routing, activation, reduction and first-token selection run on CPU.
Hardware: Ryzen 7 8700G; kernel 7.0.0-42-generic.
The workload warms up once before the sampler starts. The trace contains one
subsequent prefill. Source markers and query timestamps share CLOCK_MONOTONIC.
The sampler runs on CPU 6, the workload on CPUs 0-3.

Sampler provenance: xth7z/xdna-npu-activity, local commit
7b2461c6758ea28757b69aa9668531a4717baf04.
sample_hwctx.c adds TARGET_PID filtering before writing context records.
The ioctl reads driver-wide hardware contexts but only the owned workload's
records are retained. No prompt labels or expert labels are inferred.
The sampler uses DRM_IOCTL_AMDXDNA_GET_INFO / HW_CONTEXTS, param 5.
The visible contexts are persistent across idle and active intervals.
Submissions and completions indicate command progress. They do not quantify
NPU internal cache events, active execution cycles, expert identity or utilization.

Files:
samples.bin.gz: lossless raw capture.
ready.json: workload PID and warmup command count.
prefill.json: workload interval, own dispatch count, first token.
sampler.log and workload.log: acquisition logs.
summary.json: metrics independently decoded from the raw capture.
plot_trace.py: binary decoder, consistency checks and timeline generation.
timeline.png and timeline.pdf: activity figures.
workload.py and capture.py: acquisition scripts.
sample_hwctx.c: PID-filtered sampler source.

Validation:
461284 queries; zero errors; 1474 submissions and 1474 completions.
Observed deltas equal the workload's own dispatch count.
Counter increments outside the prefill interval (with 1 ms boundary tolerance)
are zero. Both contexts remain allocated in idle intervals.
Prefill duration includes host computation and NPU dispatch/copies.
One observation demonstrates activity visibility. Classification accuracy has
not been evaluated by this capture.
