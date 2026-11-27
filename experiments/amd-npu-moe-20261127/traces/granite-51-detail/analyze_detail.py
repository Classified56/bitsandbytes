"""Align an owned process's instrumentation with its driver context trace."""
from pathlib import Path
import gzip
import json
import struct
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
info=json.loads((root/"prefill.json").read_text())
markers=json.loads((root/"markers.json").read_text())
layers=sorted([m for m in markers if m["kind"]=="layer"],key=lambda m:m["begin_ns"])
experts=sorted([m for m in markers if m["kind"]=="expert"],key=lambda m:m["begin_ns"])
commands=sorted([m for m in markers if m["kind"]=="command"],key=lambda m:m["begin_ns"])
assert len(layers)==24 and len(commands)==info["dispatches"]
assert all(sum(e["tokens"] for e in experts if e["layer"]==i)==51*8 for i in range(24))
raw=gzip.decompress((root/"samples.bin.gz").read_bytes())
h,c=struct.Struct("<QQiiII"),struct.Struct("<IIIIqQQQQQ")
pos=8;previous={};events=[];samples=[];errors=0;contexts=set()
while pos<len(raw):
    begin,end,rc,err,size,nctx=h.unpack_from(raw,pos);pos+=h.size
    errors+=rc!=0
    samples.append((begin,end))
    for _ in range(nctx):
        cid,col,cols,pad,pid,sub,comp,mig,pre,hwerr=c.unpack_from(raw,pos);pos+=c.size
        assert pid==info["pid"] and hwerr==0
        contexts.add(cid)
        last_comp,last_begin=previous.get(cid,(comp,begin))
        if comp>last_comp:
            events.append(dict(begin_ns=last_begin,end_ns=end,context=cid,count=comp-last_comp))
        previous[cid]=(comp,begin)
events.sort(key=lambda e:e["end_ns"])
assert errors==0 and sum(e["count"] for e in events)==len(commands)
# A completion became visible between two query observations. Match only when
# the timing interval intersects one owned synchronous call.
starts=np.array([m["begin_ns"] for m in commands])
ends=np.array([m["end_ns"] for m in commands])
shape_context=collections.defaultdict(collections.Counter)
unique=0
for event in events:
    match=np.flatnonzero((starts<=event["end_ns"]) & (ends>=event["begin_ns"]))
    if len(match)==1 and event["count"]==1:
        m=commands[match[0]]
        unique+=1
        shape_context[f'{m["k"]}x{m["n"]}'][event["context"]]+=1
expert_durations=np.array([(m["end_ns"]-m["begin_ns"])/1e6 for m in experts])
expert_by_layer=collections.Counter(e["layer"] for e in experts)
report=dict(prefill_ms=(info["end_ns"]-info["begin_ns"])/1e6,
    layers=len(layers),nonempty_experts=len(experts),
    nonempty_experts_per_layer=dict(expert_by_layer),commands=len(commands),
    observed_completion_increments=sum(e["count"] for e in events),
    single_completion_samples=sum(e["count"]==1 for e in events),
    max_completion_increment_per_sample=max(e["count"] for e in events),
    timing_matches_to_single_owned_call=unique,
    context_projection_timing_matches={k:dict(v) for k,v in shape_context.items()},
    expert_ms_median=float(np.median(expert_durations)),expert_ms_min=float(expert_durations.min()),
    expert_ms_max=float(expert_durations.max()),
    note="Layer and expert labels are owned-process instrumentation, not inferred from driver counters.")
(root/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
t0=info["begin_ns"]
def ms(ns): return (ns-t0)/1e6
et=np.array([ms(e["end_ns"]) for e in events])
cumulative=np.cumsum([e["count"] for e in events])
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(3,1,figsize=(13,9),gridspec_kw={"height_ratios":[1.4,1,1.2]})
fig.suptitle("Granite prefill: driver command trace aligned with owned workload markers",
    fontsize=15,fontweight="bold",x=.08,ha="left",y=.98)
fig.text(.08,.925,"51 tokens | 24 layers | one prefill | labels supplied by workload instrumentation",color="#526177")
ax[0].step(et,cumulative,where="post",color="#008cc2",lw=1.3)
for m in layers:
    a,b=ms(m["begin_ns"]),ms(m["end_ns"])
    ax[0].axvspan(a,b,color="#dbe5f0" if m["layer"]%2==0 else "#f3f6fa")
    ax[0].axvline(a,color="#6c7e93",lw=.4,alpha=.5)
    ax[0].text((a+b)/2,len(commands)*1.045,str(m["layer"]),ha="center",fontsize=8)
ax[0].set_ylim(0,len(commands)*1.15)
ax[0].set_xlim(0,report["prefill_ms"])
ax[0].set_ylabel("Cumulative completed\nNPU commands")
ax[0].set_xlabel("Milliseconds since prefill start (labels above = layer index)")
zoom=[m for m in experts if m["layer"]==0][:10]
za,zb=ms(zoom[0]["begin_ns"])-.4,ms(zoom[-1]["end_ns"])+.4
colors={cid:color for cid,color in zip(sorted(contexts),["#008cc2","#e77c2b"])}
for cid in sorted(contexts):
    xs=[ms(e["end_ns"]) for e in events if e["context"]==cid and za<ms(e["end_ns"])<zb]
    ax[1].scatter(xs,[cid]*len(xs),marker="|",s=140,color=colors[cid],label=f"context {cid}")
ax[1].set_ylim(.65,2.65)
ax[1].set_yticks(sorted(contexts));ax[1].set_ylabel("Observed context")
ax[1].legend(frameon=False,loc="upper right",ncol=2)
ax[1].set_xlabel("Milliseconds since prefill start")
ax[1].set_title("Layer 0, first 10 executed experts — completion events from the separate observer",loc="left",fontsize=11)
for m in zoom:
    a,b=ms(m["begin_ns"]),ms(m["end_ns"])
    for target in ax[1:]:
        target.axvline(a,color="#697c90",lw=.6,ls="--",alpha=.6)
    ax[2].broken_barh([(a,b-a)],(m["expert"]-.3,.6),facecolors="#dce6f2",edgecolors="#778da5")
    ax[2].text((a+b)/2,m["expert"],f'{m["tokens"]} tok',fontsize=8,va="center",ha="center")
ax[2].set_yticks([m["expert"] for m in zoom])
ax[2].invert_yaxis()
ax[2].set_ylabel("Expert index\n(workload markers)")
ax[2].set_xlabel("Milliseconds since prefill start")
ax[2].set_title("Actual expert windows and routed-token counts recorded inside the owned workload",loc="left",fontsize=11)
for target in ax[1:]:
    target.set_xlim(za,zb)
for target in ax:
    target.grid(axis="y",alpha=.2)
fig.text(.08,.025,"Both contexts are reused across layers and experts. Counter observations alone contain no layer or expert identifiers.",
    color="#526177",fontsize=10)
fig.subplots_adjust(left=.09,right=.98,top=.85,bottom=.10,hspace=.62)
fig.savefig(root/"detail.png",dpi=170)
print(json.dumps(report,indent=2))
