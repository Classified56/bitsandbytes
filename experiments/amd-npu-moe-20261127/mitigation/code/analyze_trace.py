"""Verify fixed command transcripts for two different owned input prompts."""
import gzip
import json
from pathlib import Path
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
trace=root/"trace"
records=json.loads((trace/"records.json").read_text())
raw=gzip.decompress((trace/"samples.bin.gz").read_bytes()) if (trace/"samples.bin.gz").exists() else (trace/"samples.bin").read_bytes()
header=struct.Struct("<QQiiII")
context=struct.Struct("<IIIIqQQQQQ")
previous={}
events=[]
batches=[]
pos=8
errors=0
while pos<len(raw):
    begin,end,rc,err,size,count=header.unpack_from(raw,pos)
    pos+=header.size
    errors+=rc!=0
    batch=[]
    for _ in range(count):
        cid,col,cols,pad,pid,sub,comp,mig,pre,hwerr=context.unpack_from(raw,pos)
        pos+=context.size
        assert hwerr==0
        old,old_begin=previous.get(cid,(comp,begin))
        if comp>old:
            batch.append(dict(begin_ns=old_begin,end_ns=end,context=cid,count=comp-old))
            for offset in range(comp-old):
                events.append(dict(begin_ns=old_begin,end_ns=end,context=cid))
        previous[cid]=(comp,begin)
    if batch:
        batches.append(batch)
assert pos==len(raw) and errors==0
events.sort(key=lambda e:e["end_ns"])
reports=[]
curves=[]
for r in records:
    selected=[e for e in events if e["begin_ns"]<=r["end_ns"] and e["end_ns"]>=r["begin_ns"]]
    assert len(selected)==r["dispatches"]
    sequence=[e["context"] for e in selected]
    selected_batches=[batch for batch in batches if any(e["begin_ns"]<=r["end_ns"] and e["end_ns"]>=r["begin_ns"] for e in batch)]
    totals={}
    curve=[]
    merged=0
    for batch in selected_batches:
        for e in batch:
            totals[e["context"]]=totals.get(e["context"],0)+e["count"]
        progress=sum(totals.values())
        ids=sorted(totals)
        if len(ids)==2:
            difference=totals[ids[0]]-totals[ids[1]]
            if r["mode"]=="fixed32":
                assert difference in (0,1)
            curve.append((progress,difference))
        if sum(e["count"] for e in batch)>1:
            merged+=1
    curves.append((r["prompt"],r["mode"],curve))
    reports.append(dict(prompt=r["prompt"],mode=r["mode"],commands=len(selected),
        sequence=sequence,first_token=r["first_token"],
        merged_observation_batches=merged,counts_by_context=totals,
        layer_budgets=[s["commands"] for s in r["layers"]]))
fixed=[r for r in reports if r["mode"]=="fixed32"]
assert len(fixed)==2
assert fixed[0]["counts_by_context"]==fixed[1]["counts_by_context"]
assert fixed[0]["layer_budgets"]==fixed[1]["layer_budgets"]==[190]*24
assert len(fixed[0]["sequence"])==4560
assert len(set(fixed[0]["sequence"]))==2

(trace/"verification.json").write_text(json.dumps(dict(query_errors=errors,
    fixed_order_consistent_with_alternating_projection_calls=True,
    fixed_sequences_identical=fixed[0]["sequence"]==fixed[1]["sequence"],
    fixed_merged_observation_batches=[r["merged_observation_batches"] for r in fixed],
    fixed_commands=4560,
    fixed_per_layer_commands=190,reports=reports),indent=2)+"\n")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,2,figsize=(11,4))
for index,prompt in enumerate((0,1)):
    for mode,style in (("baseline","--"),("fixed32","-")):
        r=next(r for r in reports if r["prompt"]==prompt and r["mode"]==mode)
        curve=next(c for p,m,c in curves if p==prompt and m==mode)
        xx,yy=zip(*curve)
        ax[index].step(xx,yy,where="post",ls=style,
            label=f"{mode}: {r['commands']} commands",lw=1.5)
    ax[index].set_title(f"Input {prompt+1}, 256 tokens")
    ax[index].set_xlabel("Cumulative completed commands")
    ax[index].axhspan(0,1,color="#dbe9ed",alpha=.5)
    ax[index].legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.20))
ax[0].set_ylabel("Completed gate/up minus down")
fig.suptitle("Fixed command count and context order for two different inputs")
fig.subplots_adjust(bottom=.32,wspace=.25,top=.82)
fig.savefig(root/"command_sequences.png",dpi=170)
print("Fixed transcript PASS: 4560 commands, 190 per layer, context order consistent with fixed alternating calls")
