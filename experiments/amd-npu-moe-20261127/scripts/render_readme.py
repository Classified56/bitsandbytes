"""Render all aggregate results and figures directly in the experiment README."""
from pathlib import Path
import csv
import json
import re
import statistics

root=Path(__file__).resolve().parents[1]
parts=[]
def add(text=""):
    parts.append(text.strip()+"\n")
def load(path):
    return json.loads((root/path).read_text())
def table(headers, rows):
    add("| "+" | ".join(headers)+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+
        "\n".join("| "+" | ".join(map(str,row))+" |" for row in rows))
def figure(alt,path):
    assert (root/path).is_file(),path
    add(f"![{alt}]({path})")

add("# AMD NPU MoE experiments")
add("Results completed on **27 November 2026** for Granite and Phi. All aggregate numerical results are shown below. "
    "[FINAL_RESULTS.txt](FINAL_RESULTS.txt) provides the same results as compact text tables; the experiment directories contain code, prompts, observations, classifier checkpoints and figures.")
add("[📊 Classification](#classification-results) · [🔎 NPU traces](#trace-results) · "
    "[🛡️ Mitigation](#mitigation-results) · [🧪 Reproduction](#reproduction)")
add('<a id="classification-results"></a>')
add("## 📊 Prompt classification")
add("These experiments compare **exact expert token counts** with **ideal kernel counts calculated from routing ground truth**. "
    "They assume known expert identities and boundaries. All inputs contain **256 tokens per model**. "
    "Top-1 accuracy is the mean ± sample SD over five training seeds using a 64-unit MLP. "
    "The SD describes seed variation on one fixed split.")
table(["Dataset","Classes","Samples","Train / validation / test","Chance","Runtime"],
    [["Synthetic medical topics",8,160,"96 / 32 / 32","12.50%","CPU; Phi Q4_K_M"],
     ["Natural MedQuAD subset",20,160,"80 / 40 / 40","5.00%","GPU BF16; exploratory"],
     ["Natural MedQuAD subset",50,400,"200 / 100 / 100","2.00%","GPU BF16; exploratory"],
     ["Natural MedQuAD",100,800,"400 / 200 / 200","1.00%","GPU BF16; primary cohort"],
     ["Controlled medical templates",32,640,"384 / 128 / 128","3.125%","GPU BF16; validation-selected task"]])
add("### Synthetic medical topics")
report=load("classification/synthetic/ground-truth/classification.json")
rows=[]
for model in ["granite","phi"]:
    x=[r["test_accuracy"]*100 for r in report["results"] if r["model"]==model and r["feature"]=="exact_tokens"]
    y=[r["test_accuracy"]*100 for r in report["results"] if r["model"]==model and r["feature"]=="ideal_kernel_counts"]
    rows.append([model.capitalize(),f"{statistics.mean(x):.2f} ± {statistics.stdev(x):.2f}%",
        f"{statistics.mean(y):.2f} ± {statistics.stdev(y):.2f}%",f"{statistics.mean(x)-statistics.mean(y):.2f}"])
table(["Model","Exact token counts","Ideal kernel counts","Drop (pp)"],rows)
figure("Eight-class synthetic prompt classification","classification/synthetic/ground-truth/classification.png")
add("Template identities are disjoint across splits. This pilot has four held-out samples per class. "
    "[Dataset, code and protocol](classification/synthetic/README.txt).")
add("### Natural MedQuAD questions")
rows=[]
for r in load("classification/natural/COMPARISON.json"):
    rows.append([r["model"].capitalize(),r["classes"],
        f'{r["exact_mean_pct"]:.2f} ± {r["exact_sd_pp"]:.2f}%',
        f'{r["kernel_mean_pct"]:.2f} ± {r["kernel_sd_pp"]:.2f}%',f'{r["drop_pp"]:.2f}'])
table(["Model","Classes","Exact token counts","Ideal kernel counts","Drop (pp)"],rows)
figure("Natural medical-question classification across class counts","classification/natural/classification_by_classes.png")
add("The primary cohort uses 100 classes with **4 training, 2 validation and 2 test questions per class**. "
    "The 20/50-class results are nested exploratory subsets added after the primary result. "
    "Questions and exact tokenized input prefixes are disjoint across splits. Both models use official BF16 checkpoints and process all positions in every FFN. "
    "These conditions differ from the synthetic Phi Q4_K_M pilot. [Dataset and methods](classification/natural/README.txt).")
add("### Controlled medical templates")
rows=[]
for r in load("classification/controlled/comparison.json"):
    rows.append([r["model"].capitalize(),f'{r["exact_mean_pct"]:.2f} ± {r["exact_sd_pp"]:.2f}%',
        f'{r["kernel_mean_pct"]:.2f} ± {r["kernel_sd_pp"]:.2f}%',f'{r["drop_pp"]:.2f}'])
table(["Model","Exact token counts","Ideal kernel counts","Drop (pp)"],rows)
figure("Held-out controlled medical-template classification","classification/controlled/classification.png")
add("The selected task has **32 classes and 640 prompts**, with **12/4/4 prompts per class**. "
    "Its inputs use topic names, authored templates and neutral continuation, with **zero source-reference words**. "
    "Template and source-question memberships are disjoint across splits. "
    "The shared configuration was chosen using validation exact-load accuracy near 90%, then evaluated on a previously uncollected held-out test split. "
    "[Selection record and complete methods](classification/controlled/README.txt).")
add("### Full validation calibration grid")
grid=load("classification/controlled/calibration.json")
rows=[]
for words in [0,16,64]:
    for n in [32,64,100]:
        vals={r["model"]:r["dev_mean_pct"] for r in grid if r["reference_words"]==words and r["classes"]==n}
        rows.append([words,n,f'{vals["granite"]:.2f}%',f'{vals["phi"]:.2f}%',"Selected" if (words,n)==(0,32) else ""])
table(["Reference words","Classes","Granite validation","Phi validation","Selection"],rows)
figure("Validation-only calibration grid for both models","figures/calibration-grid.png")
add("The selection objective minimizes mean absolute distance from 90% across the two models, using classifier seeds 0–2. "
    "Ideal-kernel accuracy and test results were excluded from configuration selection. Final held-out results use seeds 0–4. "
    "The natural-question and controlled-template tasks have different distributions and training sample counts.")
add('<a id="trace-results"></a>')
add("## 🔎 NPU traces")
add("The measured AMD host is a **Ryzen 7 8700G / XDNA1**, with **four host threads and one AIE compute core**. "
    "A separate process samples driver hardware-context counters for the owned workload PID. "
    "Expert matmuls execute on the NPU; routing, attention and other operations remain on the CPU.")
cases=[("Granite activity 51","traces/granite-51-activity",51),
       ("Granite detail 51","traces/granite-51-detail",51),
       ("Granite 256","traces/granite-256",256),("Phi 256","traces/phi-256",256)]
rows=[]
for label,path,n in cases:
    r=load(path+"/prefill.json")
    log=(root/path/"sampler.log").read_text()
    queries,errors,ns=map(int,re.search(r"DONE samples=(\d+) failures=(\d+) elapsed_ns=(\d+)",log).groups())
    rows.append([f"[{label}]({path})",n,f'{(r["end_ns"]-r["begin_ns"])/1e6:,.3f}',f'{r["dispatches"]:,}',
        f"{queries:,}",f"{queries/ns*1e6:.2f}",errors])
table(["Capture","Input tokens","Prefill (ms)","Commands","Queries","Query rate (kHz)","Errors"],rows)
figure("Granite prefill activity observed by an independent process","traces/granite-51-activity/timeline.png")
add("Context allocation persists during idle intervals. Counter increments reveal command progress. "
    "Driver counters do not directly provide matrix dimensions or pure compute-cycle timing.")
add("### Layer and expert alignment")
figure("Granite layer and expert activity aligned to workload markers","traces/granite-51-detail/detail.png")
add("The layer/expert labels and exact token loads in these plots come from **internal timing markers**. "
    "All 1,474 observed completion increments in this detailed capture align with individual owned kernel calls. "
    "Automatic layer/expert identification from the observer alone has not been evaluated.")
add("### Per-kernel timing")
rows=[]
for cid,r in load("traces/granite-51-detail/kernel_time_summary.json").items():
    rows.append([cid,"gate/up" if cid=="1" else "down",r["commands"],
        f'{r["counter_elapsed_median_us"]:.3f}',f'{r["api_elapsed_median_us"]:.3f}',
        f'{r["median_submit_observation_window_us"]:.3f}'])
table(["Context","Projection","Commands","Counter submit→complete (µs)","API call (µs)","Observation window (µs)"],rows)
add("Values are medians from the 51-token detailed capture. API calls include copying and synchronization. "
    "[All 1,474 kernel timing records](traces/granite-51-detail/kernel_times.csv).")
add("### First-layer kernel timings")
rows=[]
with (root/"traces/granite-51-detail/kernel_times.csv").open() as file:
    observed=list(csv.DictReader(file))
experts={r["expert"]:r["tokens"] for r in load("traces/granite-51-detail/markers.json") if r["kind"]=="expert" and r["layer"]==0}
for expert in range(32):
    entries=[r for r in observed if int(r["marker_layer"])==0 and int(r["marker_expert"])==expert]
    times={int(r["context_id"]):float(r["counter_elapsed_estimate_us"]) for r in entries}
    rows.append([expert,f'{times[1]:.1f}' if 1 in times else "—",f'{times[2]:.1f}' if 2 in times else "—",experts.get(expert,0)])
table(["Expert","gate/up (µs)","down (µs)","Actual tokens"],rows)
add("This layer has 31 nonempty experts, 62 kernel calls and 408 token assignments (51 tokens × top-8 routing). "
    "Every nonempty expert fits in one physical 32-row block.")
add("### Kernel counts bound token loads")
add("Each expert's real tokens are batched into 32-row blocks; the last block is padded. "
    "Granite uses **two kernels per block**. The original Phi trace uses **three kernels per block**, because gate and up execute separately.")
g=load("traces/granite-256/summary.json")
p=load("traces/phi-256/summary.json")
rows=[]
for b in range(9):
    rows.append(["0" if b==0 else f"{32*(b-1)+1}–{32*b}",2*b,3*b,
        g["bin_counts"].get(str(b),0),p["bin_counts"].get(str(b),0)])
table(["Token interval","Granite kernels","Phi kernels","Granite layer-expert positions","Phi layer-expert positions"],rows)
table(["Model","Input tokens","Layer-expert positions","Nonempty positions","Intervals containing true load"],
    [["Granite",256,768,g["nonempty_expert_executions"],f'{g["bounds_containing_actual_count"]} / 768'],
     ["Phi",256,512,p["nonempty_expert_executions"],f'{p["bounds_containing_actual_count"]} / 512']])
figure("Granite kernel counts and per-expert token intervals","traces/granite-256/token_ranges.png")
figure("Phi kernel counts and per-expert token intervals","traces/phi-256/token_ranges.png")
add("These interval checks use the internally supplied expert identity/windows. "
    "The 32-row granularity is specific to this kernel implementation. "
    "In native Phi llama.cpp, the final FFN computes only the selected last position; the GPU ground-truth collectors above compute all positions. "
    "[Granite per-expert records](traces/granite-256/expert_token_ranges.csv) · "
    "[Phi per-expert records](traces/phi-256/expert_token_ranges.csv).")
add('<a id="mitigation-results"></a>')
add("## 🛡️ Mitigation")
add("The same banked/fused BF16 backend is used on both sides of each latency comparison. "
    "Phi combines gate/up into one projection in these runs, giving **two kernels per block**. "
    "Weight buffers occupy approximately **96 MiB for Granite** and **360 MiB for Phi**, plus scratch buffers.")
table(["Mode","Execution schedule"],
    [["baseline","Whole expert batches"],
     ["slots32","Randomized 32-token segments with tail padding"],
     ["fixed32","slots32 plus dummy segments to a public fixed per-layer budget"]])
add("For a layer with public assignment count A and E experts, the fixed slot budget is "
    "**min(A, floor((A + 31E) / 32))**. Dummy segments execute real NPU matmuls; their outputs are discarded. "
    "Real routing and reduction order are preserved. Slot order uses fresh operating-system randomness.")
add("### Latency and command budgets")
add("Median of three timed requests after one warmup, from token IDs ready to greedy first token. "
    "Model loading, compilation warmup and observer polling are excluded. Added latency is relative to the matched baseline.")
rows=[]
for r in load("mitigation/results.json"):
    rows.append([r["model"].capitalize(),r["length"],r["mode"],f'{r["median_ms"]:,.2f}',
                 f'{r["overhead_percent"]:+.2f}%',f'{r["commands"]:,}'])
table(["Model","Input tokens","Mode","Latency (ms)","Added latency","Commands"],rows)
figure("Matched mitigation latency and overhead","figures/mitigation-performance.png")
add("The small negative slots32 result for Phi-51 is a three-run timing observation. "
    "It does not establish a repeatable speedup. Slot randomization retains input-dependent total command counts; fixed32 removes that count variation for a public input length.")
add("### Output correctness")
correct=load("mitigation/correctness.json")
table(["Check","Result"],
    [["Full-logit comparisons against matched baseline",len(correct)],
     ["Maximum same-backend logit difference",max(r["max_logit_error"] for r in correct)],
     ["Routing and real output positions","Preserved"]])
add("### Independent observer validation")
v=load("mitigation/trace/verification.json")
rows=[]
for prompt,label in [(0,"A"),(1,"B")]:
    a=next(r for r in v["reports"] if r["prompt"]==prompt and r["mode"]=="baseline")
    b=next(r for r in v["reports"] if r["prompt"]==prompt and r["mode"]=="fixed32")
    rows.append(["Granite",label,a["commands"],b["commands"],v["query_errors"]])
ph=load("mitigation/phi-trace/verification.json")
rows.append(["Phi","A","—",ph["observed_commands"],ph["query_errors"]])
table(["Model","256-token input","Baseline commands","Fixed32 commands","Query errors"],rows)
figure("Counter sequence comparison for two different Granite inputs","mitigation/command_sequences.png")
add("Both defended Granite inputs produce **4,560 commands**, **190 per layer**, with identical alternating context sequences. "
    "Phi produces **1,926 commands**, with **62 per ordinary layer and 4 in the final FFN**. "
    "Every defended completion is individually observed; each Granite baseline has one merged observation batch.")
add("The measured protection covers **command totals and context order**. "
    "Host timing gaps, CPU cache access and memory-address observations remain outside the demonstrated protection. "
    "**Prompt classification accuracy after mitigation has not been evaluated.** "
    "Supplying internal expert identities/windows would expose information beyond this observer transcript. "
    "[Implementation and complete records](mitigation/README.txt).")
add('<a id="reproduction"></a>')
add("## 🧪 Reproduction and files")
table(["Location","Contents"],
    [["[classification/](classification)","Three task families, frozen prompts, routes, classifiers and predictions"],
     ["[traces/](traces)","Four independent observer captures, timing exports and interval validation"],
     ["[mitigation/](mitigation)","Scheduler, latency repetitions, full logits and two observer-validation captures"],
     ["[runtime/](runtime/README.md)","Pinned shared kernel, configurable environment and Phi build"],
     ["[provenance/](provenance)","Source hashes and original acquisition code"]])
add("[Reproduction commands](REPRODUCE.md) · [Verification report](VERIFICATION.json) · "
    "[File hashes](SHA256SUMS.json) · [Data attribution and licenses](THIRD_PARTY_NOTICES.md)")
add("To refresh this page from the archived reports, run **python scripts/render_readme.py**. "
    "To regenerate the two overview figures, run **python scripts/plot_results.py**. "
    "Model checkpoints are obtained separately; included .pt files contain the small learned classifiers.")
(root/"README.md").write_text("\n".join(parts))
print("Rendered README with",len(parts),"blocks and",sum(p.startswith("![") for p in parts),"embedded figures")
