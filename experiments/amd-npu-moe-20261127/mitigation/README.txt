AMD XDNA1 MoE mitigation, 27 November 2026

Implemented randomized 32-token execution slots with a fixed public slot count
per layer. This adapts the paper's randomized slotted execution and padding
to the physical 32-row kernel used by this AMD backend.

Each layer:
1. Stage all expert weights once into reusable per-layer device buffers.
2. Split each expert's assignments into 32-token segments and pad tail segments.
3. Add dummy segments to the public budget min(A, floor((A+31*E)/32)).
   A is the public assignment count, E is the expert count.
4. Shuffle the complete segment list using fresh operating-system randomness.
5. Execute fused gate/up then down for every segment.
6. Restore real outputs to their original positions, discard dummy outputs,
   and combine in the original routing/reduction order.

CPU routing, attention and activation remain on the CPU. All expert matmuls
execute on one XDNA1 AIE compute core. The scheme preserves real routing.
Both projections always process 32 rows, including dummy segments.

The public budget follows sum ceil(L_e/32) <= floor((sum L_e + 31*E)/32).
Since each nonempty expert has at least one assignment, the count is also
bounded by A. check_budget.py exhaustively validates small configurations.
At 256 prompt tokens this gives 95 slots per Granite layer, and 31 slots
per ordinary Phi layer. Phi's final FFN has one output position, hence two
assignments and a two-slot budget.

Performance comparison:
baseline: same banked/fused BF16 backend, ordinary whole expert execution.
slots32: randomized physical blocks, real slot count retained.
fixed32: randomized blocks plus public fixed count.
Four host threads on CPUs 0-3, one AIE compute core. One warmup and three
timed requests per model/mode/input length. Input text is the same neutral
geography text used in the November 26 measurements. Timing begins with token
IDs ready and ends at greedy token selection, using a fresh KV cache.
Model loading/JIT warmup are excluded. Raw records and exact logits are
retained in results/. PROTOCOL.json describes the planned settings.
The benchmark waited for the concurrent classification acquisition to exit.
The earlier granite-pilot was only a functional check and is excluded from
the performance summary because another CPU workload was active.

Phi-specific optimization:
Gate and up use one concatenated BF16 projection (K4096,N1920), followed by
down (K960,N4096). This changes the prior three-command block to two commands.
Both Phi baseline and defenses include fusion and staging all 16 experts.
The baseline in FINAL_RESULTS.txt therefore differs from the earlier Phi
adapter's separate gate/up baseline. The per-layer weight banks use about
96 MiB for Granite and 360 MiB for Phi, plus input/output scratch buffers.

Validation:
verify_scheduler.py uses a CPU stand-in to check random permutation,
output placement, 32-row tails, dummy-output discard and bank reuse.
Actual NPU measurements compare all logits across same-backend modes.
correctness.json records the per-run maximum logit error.
No differences were found in any of the 24 comparisons.

Scope:
Randomization obscures consecutive expert runs in the observed context stream.
Fixed budgets remove input-dependent per-layer command counts for a fixed
public prompt length. The two projections emit the same context order per slot.
Expert labels/boundaries from in-process instrumentation are privileged ground
truth; if supplied to an adversary they can undo the intended hiding of identity.
Packing/scatter gaps, CPU cache access, host routing, memory addresses and
command timing remain possible observations. This experiment does not measure
adapted prompt classification accuracy or establish protection for all channels.

Reproduction:
Use the existing configured qwen-performance-20261111/run_amd.sh environment.
The node directory is /mnt/lexar-ssd/tianhong/amd-mitigation-20261127.
Compile code/phi_runner.cpp against the earlier patched llama.cpp library to
code/phi_runner.so. Code/run_benchmarks.py executes six isolated mode processes.
Locally run /usr/bin/python3 code/summarize.py with NumPy to reproduce tables.
code/granite_trace.py, capture_trace.py and capture_phi_trace.py acquire
PID-filtered driver traces after the timing runs. Monitor overhead is excluded
from FINAL_RESULTS latency numbers.

Independent observer results:
trace/ includes two neutral 256-token inputs on Granite. The observed baseline
command counts differ (3782 and 3812). Both defended requests have 4560 commands,
2280 per context, with the identical alternating context sequence. Each
defended completion was individually observed. One observer query coalesced
multiple baseline completions for each baseline request; no merged ordering
claim is made for those queries.

phi-trace/ records one 256-token Phi request after warmup. The observer captured
1926 completions, 963 per context, with no merged command batches. The expected
software budget is 62 commands in each of the first 31 FFNs and 4 in the last.
Both sampler runs reported zero query failures. These traces validate the
counter transcript properties, not an adapted classifier accuracy result.
