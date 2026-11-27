"""Generate the combined result tables from archived numerical reports."""
from pathlib import Path
import json
import re

root=Path(__file__).resolve().parents[1]
def read(path): return json.loads((root/path).read_text())
lines=[
"AMD NPU MoE experiments / 27 November 2026",
"",
"PROMPT CLASSIFICATION / ground truth and ideal 32-row kernel counts",
"Top-1 accuracy %, mean +/- sample SD over five training seeds.",
"All prompts: 256 tokens/model. Kernel counts are calculated from measured routes.",
"",
"Cohort                   Classes Samples Train Dev Test Runtime",
"Synthetic                      8     160    96  32   32 CPU; Phi Q4_K_M",
"Natural MedQuAD               20     160    80  40   40 GPU BF16; exploratory",
"Natural MedQuAD               50     400   200 100  100 GPU BF16; exploratory",
"Natural MedQuAD              100     800   400 200  200 GPU BF16; primary",
"Controlled templates          32     640   384 128  128 GPU BF16; selected on validation",
"",
"Cohort                 Model    Classes Exact_mean Exact_SD Kernel_mean Kernel_SD Drop_pp"]
# Preserve every completed classification cohort in the original concise tables.
pilot=(root/"classification/synthetic/ground-truth/FINAL_RESULTS.txt").read_text()
pmeans={}
for line in pilot.splitlines():
    fields=line.split()
    if len(fields)==5 and fields[0] in ("granite","phi"):
        pmeans[fields[0],fields[1]]=(float(fields[2]),float(fields[3]))
for model in ("granite","phi"):
    exact,esd=pmeans[model,"exact_tokens"]
    kernel,ksd=pmeans[model,"ideal_kernel_counts"]
    lines.append(f'{"Synthetic":23}{model:9}{8:7}{exact:11.2f}{esd:9.2f}{kernel:12.2f}{ksd:10.2f}{exact-kernel:8.2f}')
natural=(root/"classification/natural/FINAL_RESULTS.txt").read_text()
for line in natural.splitlines():
    fields=line.split()
    if len(fields)==7 and fields[0] in ("granite","phi"):
        model,n,exact,esd,kernel,ksd,drop=fields
        lines.append(f'{"Natural MedQuAD":23}{model:9}{int(n):7}{float(exact):11.2f}{float(esd):9.2f}{float(kernel):12.2f}{float(ksd):10.2f}{float(drop):8.2f}')
controlled=(root/"classification/controlled/FINAL_RESULTS.txt").read_text()
for line in controlled.splitlines():
    fields=line.split()
    if len(fields)==6 and fields[0] in ("granite","phi"):
        model,exact,esd,kernel,ksd,drop=fields
        lines.append(f'{"Controlled templates":23}{model:9}{32:7}{float(exact):11.2f}{float(esd):9.2f}{float(kernel):12.2f}{float(ksd):10.2f}{float(drop):8.2f}')
lines += ["", "CONTROLLED TASK / validation calibration grid, exact-load accuracy %",
"Reference_words Classes Granite Phi"]
start=controlled.index("Reference_words Classes Granite Phi")
lines += controlled[start:].splitlines()[1:]
lines += ["Selected using validation only: 32 classes, 0 reference words.",
          "", "NPU OBSERVATION / independent PID-filtered driver monitor",
          "Case                   Tokens Prefill_ms Commands Queries Query_kHz Query_errors"]
cases=[
("Granite activity 51","traces/granite-51-activity",51),
("Granite detail 51","traces/granite-51-detail",51),
("Granite 256","traces/granite-256",256),
("Phi 256","traces/phi-256",256)]
for name,folder,tokens in cases:
    summary=read(folder+"/summary.json")
    workload=read(folder+"/prefill.json")
    log=(root/folder/"sampler.log").read_text()
    samples,failures,ns=map(int,re.search(r"DONE samples=(\d+) failures=(\d+) elapsed_ns=(\d+)",log).groups())
    commands=workload["dispatches"]
    duration_ms=(workload["end_ns"]-workload["begin_ns"])/1e6
    lines.append(f'{name:25}{tokens:6}{duration_ms:11.3f}{commands:9}{samples:8}{samples/ns*1e6:10.2f}{failures:13}')
lines += ["", "TOKEN-RANGE VALIDATION / identities and windows supplied by internal markers",
          "Model    Tokens Layer_expert_positions Nonempty Bounds_containing_truth"]
for model,folder in [("Granite","traces/granite-256"),("Phi","traces/phi-256")]:
    s=read(folder+"/summary.json")
    lines.append(f'{model:9}{256:6}{s["expert_positions"]:23}{s["nonempty_expert_executions"]:9}{s["bounds_containing_actual_count"]:24}')
lines += ["", "Token_range  Granite_total_kernels Phi_total_kernels Granite_positions Phi_positions"]
g=read("traces/granite-256/summary.json")["bin_counts"]
p=read("traces/phi-256/summary.json")["bin_counts"]
for b in range(9):
    interval="0" if b==0 else f"{32*(b-1)+1}-{32*b}"
    lines.append(f'{interval:13}{2*b:21}{3*b:18}{g.get(str(b),0):18}{p.get(str(b),0):14}')
lines += ["", "PER-COMMAND TIMING / Granite detail 51, microseconds, medians",
          "Context Commands Counter_submit_to_complete API_call Observation_window"]
for cid,s in read("traces/granite-51-detail/kernel_time_summary.json").items():
    lines.append(f'{cid:8}{s["commands"]:8}{s["counter_elapsed_median_us"]:27.3f}{s["api_elapsed_median_us"]:9.3f}{s["median_submit_observation_window_us"]:19.3f}')
lines += ["", "MITIGATION PERFORMANCE / matched banked and fused BF16 backend",
          "Median of 3 warm runs; no monitoring during timed requests.",
          "Model    Tokens Mode      Latency_ms Added_pct Commands"]
for s in read("mitigation/results.json"):
    lines.append(f'{s["model"]:9}{s["length"]:6} {s["mode"]:10}{s["median_ms"]:10.2f}{s["overhead_percent"]:10.2f}{s["commands"]:9}')
correct=read("mitigation/correctness.json")
lines += ["", "Validation                              Result",
          f'{"Full-logit comparisons":40}{len(correct)}',
          f'{"Maximum same-backend logit difference":40}{max(x["max_logit_error"] for x in correct):.8g}',
          "", "MITIGATION OBSERVATION / 256 tokens",
          "Model    Input Baseline_commands Fixed_commands Query_errors"]
verify=read("mitigation/trace/verification.json")
for prompt,label in [(0,"A"),(1,"B")]:
    a=next(s for s in verify["reports"] if s["prompt"]==prompt and s["mode"]=="baseline")
    b=next(s for s in verify["reports"] if s["prompt"]==prompt and s["mode"]=="fixed32")
    lines.append(f'Granite  {label:5}{a["commands"]:17}{b["commands"]:15}{verify["query_errors"]:13}')
phi=read("mitigation/phi-trace/verification.json")
lines.append(f'Phi      A                    -{phi["observed_commands"]:15}{phi["query_errors"]:13}')
lines += ["", "Granite fixed count/order: identical across both observed inputs.",
          "Prompt classification after mitigation: not measured."]
(root/"FINAL_RESULTS.txt").write_text("\n".join(lines)+"\n")
print("Wrote",len(lines),"result lines")
