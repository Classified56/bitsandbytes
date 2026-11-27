Granite prefill command trace with owned-process timing markers

This repeats the controlled 51-token Granite experiment from ../trace.
The same sampler and workload setup are used. workload.py adds in-memory
CLOCK_MONOTONIC markers for layer forwards, nonempty expert execution, and
individual synchronous NPU matrix calls. No intentional gaps or sleeps are added
inside the prefill. Hooks and timestamp recording can perturb timings.

All layer indices, expert indices and exact token loads in detail.png come
from markers.json inside the owned process. They are ground truth for alignment.
The independent observer returns context IDs and command counters.
The figure does not demonstrate identification of layers, experts or exact loads
from counter observations alone.

There are 24 layers, 715 nonempty expert executions, and 1474 NPU commands.
Two contexts are reused across all layers and experts. Temporal alignment
maps context 1 to the combined gate/up projection, shape K=1024 N=1024,
and context 2 to the down projection, shape K=512 N=1024.
Both counters advance 737 times. Each of the 1474 observed completion
increments can be aligned with exactly one synchronous call marker in this run.

The backend pads each NPU matrix block to 32 rows. For a routed token count L,
the observed command budget per nonempty expert is 2*ceil(L/32).
693 executions used 1-32 real tokens and 2 commands.
22 executions used 33-51 real tokens and 4 commands.
Counts distinguish block budgets but do not directly encode exact token loads.
No classifier or automated layer/expert boundary recovery was evaluated.

analyze_detail.py checks binary format, PID, errors, completion counts,
instrumented routing totals, and timing overlap, and recreates detail.png.
summary.json contains the numerical alignment results.
samples.bin.gz is the lossless observer output. markers.json supplies ground truth.
workload.py and capture.py reproduce acquisition using the configured AMD
environment from ../trace and the November 26 Granite checkpoint.

Per-command timing export
Run /usr/bin/python3 kernel_times.py to regenerate kernel_times.csv.
All 737 command submissions and completions per context were individually
observed in this run. No counter update contained multiple new commands.
Times are milliseconds relative to prefill begin, durations are microseconds.
submit_first_seen_ms and complete_first_seen_ms use the end of the query
where the increment first appeared. Counter transition intervals conservatively
span from the preceding query start to the current query end.
counter_elapsed_estimate_us uses the midpoints of these two intervals.
The lower and upper bounds describe only counter-transition timing uncertainty.
Driver update latency is not bounded by this sampling interval.

marker_api_* fields use in-process timestamps around pool.mm and output
conversion, including CPU copying and synchronization. They differ from pure
NPU compute cycles. configured_M/K/N come from the known runtime configuration.
marker_layer, marker_expert and marker_real_rows are internal ground truth.
None of these marker/configuration fields are returned by the ioctl.
Median submit observation window is 11.5 us for both contexts in this capture.
Median observed submission-to-completion intervals are 490.029 us (context 1)
and 290.021 us (context 2). Median owned API-call elapsed times are
815.976 us and 597.121 us respectively.
