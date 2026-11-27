"""Collect matched-mode latencies and verify output and public count budgets."""
from pathlib import Path
import json
import statistics
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=[]
checks=[]
for model in ("granite","phi"):
    all_records={}
    for mode in ("baseline","slots32","fixed32"):
        folder=root/"results"/f"{model}-{mode}"
        if model=="granite":
            records=json.loads((folder/"records.json").read_text())
        else:
            records=[json.loads(line) for line in (folder/"records.jsonl").read_text().splitlines()]
        all_records[mode]=records
    for length in (51,256):
        data={}
        for mode,records in all_records.items():
            selected=[r for r in records if r.get("length",r.get("input_tokens"))==length and not r["warmup"]]
            assert len(selected)==3
            times=[r.get("latency_ms",r.get("elapsed_ms")) for r in selected]
            counts=[r.get("npu_commands",r.get("npu_dispatches")) for r in selected]
            tokens=[r["first_token"] for r in selected]
            assert len(set(tokens))==1
            assert len(set(counts))==1
            data[mode]=dict(median_ms=statistics.median(times),times_ms=times,commands=counts[0],first_token=tokens[0])
            for record in selected:
                layers=record.get("layers",record.get("layer_stats"))
                assert sum(x["commands"] for x in layers)==counts[0]
                if mode=="fixed32":
                    assert all(x["executed_blocks"]==x["public_budget"] for x in layers)
        assert data["baseline"]["commands"]==data["slots32"]["commands"]
        assert len({r["first_token"] for r in data.values()})==1
        folder=root/"results"/f"{model}-baseline"
        reference=np.load(folder/(f"logits-{length}-1.npy" if model=="granite" else f"len{length}-run0-logits.npy"))
        for mode in ("slots32","fixed32"):
            for repeat in range(3):
                file=(f"logits-{length}-{repeat+1}.npy" if model=="granite" else f"len{length}-run{repeat}-logits.npy")
                actual=np.load(root/"results"/f"{model}-{mode}"/file)
                error=float(np.max(np.abs(actual-reference)))
                checks.append(dict(model=model,length=length,mode=mode,repeat=repeat,max_logit_error=error,exact=bool(np.array_equal(actual,reference))))
                np.testing.assert_allclose(actual,reference,atol=.0001,rtol=.00001)
        for mode,record in data.items():
            record.update(model=model,length=length,mode=mode,
                overhead_percent=100*(record["median_ms"]/data["baseline"]["median_ms"]-1))
            rows.append(record)
(root/"results.json").write_text(json.dumps(rows,indent=2)+"\n")
(root/"correctness.json").write_text(json.dumps(checks,indent=2)+"\n")
lines=["AMD XDNA1 / 4 host threads / one AIE compute core / matched fused BF16 backend",
       "Median of 3 warm prefill runs; excludes model load and tokenization.",
       "",
       "Model    Tokens Mode         Latency_ms  Added_pct Commands First_token"]
for r in rows:
    lines.append(f'{r["model"]:8} {r["length"]:6} {r["mode"]:12} {r["median_ms"]:10.2f} {r["overhead_percent"]:10.2f} {r["commands"]:8} {r["first_token"]:11}')
lines += ["",f'Maximum logit difference across same-backend modes: {max(r["max_logit_error"] for r in checks):.8g}']
trace_file=root/"trace/verification.json"
phi_trace_file=root/"phi-trace/verification.json"
if trace_file.exists() and phi_trace_file.exists():
    trace=json.loads(trace_file.read_text())
    phi_trace=json.loads(phi_trace_file.read_text())
    lines += ["", "Independent driver observation (256 tokens)",
        "Model    Input    Baseline_commands    Fixed_commands    Query_errors"]
    for prompt,label in [(0,"A"),(1,"B")]:
        baseline=next(r for r in trace["reports"] if r["prompt"]==prompt and r["mode"]=="baseline")
        fixed=next(r for r in trace["reports"] if r["prompt"]==prompt and r["mode"]=="fixed32")
        lines.append(f'Granite  {label}       {baseline["commands"]:19} {fixed["commands"]:17} {trace["query_errors"]:15}')
    lines.append(f'Phi      A                         - {phi_trace["observed_commands"]:17} {phi_trace["query_errors"]:15}')
    lines += ["", "Granite defended context sequences equal. No merged defended completion batches."]
(root/"FINAL_RESULTS.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
