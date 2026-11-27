"""Validate observed command counts against owned expert windows and plot bins."""
from pathlib import Path
import collections
import csv
import gzip
import json
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

root=Path(__file__).resolve().parent
info=json.loads((root/"prefill.json").read_text())
markers=json.loads((root/"markers.json").read_text())
experts=sorted([m for m in markers if m["kind"]=="expert"],key=lambda m:m["begin_ns"])
calls=[m for m in markers if m["kind"]=="command"]
assert info["input_tokens"]==256 and len(calls)==info["dispatches"]
starts=np.array([e["begin_ns"] for e in experts])
ends=np.array([e["end_ns"] for e in experts])
counts=np.zeros((32,16,2),dtype=int)
raw=gzip.decompress((root/"samples.bin.gz").read_bytes())
h,c=struct.Struct("<QQiiII"),struct.Struct("<IIIIqQQQQQ")
previous={};pos=8;queries=0;errors=0;observed=0;unmatched=[];events=[]
first_ns=None
while pos<len(raw):
    begin,end,rc,err,size,n=h.unpack_from(raw,pos)
    if first_ns is None:
        first_ns=begin
    pos+=h.size
    queries+=1
    errors+=rc!=0
    for _ in range(n):
        cid,col,cols,pad,pid,sub,comp,mig,pre,hwerr=c.unpack_from(raw,pos)
        pos+=c.size
        assert pid==info["pid"] and hwerr==0 and cid in (1,2)
        old,old_begin=previous.get(cid,(comp,begin))
        assert comp>=old
        if comp>old:
            delta=comp-old
            observed+=delta
            # Ground-truth expert windows supply identity and boundaries.
            # The kernel count within each aligned window is independently observed.
            match=np.flatnonzero((starts<=end)&(ends>=old_begin))
            if len(match)==1:
                e=experts[match[0]]
                counts[e["layer"],e["expert"],cid-1]+=delta
                events.append(dict(context=cid,layer=e["layer"],expert=e["expert"],count=delta,
                    observation_begin_ns=old_begin,observation_end_ns=end))
            else:
                unmatched.append(dict(begin_ns=old_begin,end_ns=end,count=delta,matches=len(match)))
        previous[cid]=(comp,begin)
assert pos==len(raw) and errors==0 and observed==info["dispatches"]
assert not unmatched, unmatched[:5]
assert np.array_equal(counts[:,:,0],2*counts[:,:,1])
actual=np.zeros((32,16),dtype=int)
for e in experts:
    actual[e["layer"],e["expert"]]=e["tokens"]
assert np.all(actual[:31].sum(axis=1)==256*2)
assert actual[31].sum()==2  # llama.cpp gathers the output position before final FFN.
blocks=counts[:,:,1]
upper=blocks*32
lower=np.where(blocks==0,0,(blocks-1)*32+1)
covered=(actual>=lower)&(actual<=upper)
assert covered.all()
assert np.array_equal(blocks,(actual+31)//32)
rows=[]
for layer in range(32):
    for expert in range(16):
        rows.append(dict(layer=layer,expert=expert,context1_kernels=int(counts[layer,expert,0]),
            context2_kernels=int(counts[layer,expert,1]),total_kernels=int(counts[layer,expert].sum()),
            inferred_min_tokens=int(lower[layer,expert]),inferred_max_tokens=int(upper[layer,expert]),
            actual_tokens_for_validation=int(actual[layer,expert])))
with (root/"expert_token_ranges.csv").open("w") as file:
    writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
summary=dict(input_tokens=256,layers=32,expert_positions=512,nonempty_expert_executions=len(experts),
    prefill_ms=(info["end_ns"]-info["begin_ns"])/1e6,queries=queries,
    query_rate_hz=queries/((end-first_ns)/1e9),query_errors=errors,observed_completions=observed,
    workload_dispatches=info["dispatches"],unmatched_completion_events=len(unmatched),
    bounds_containing_actual_count=int(covered.sum()),bin_counts={str(k):int((blocks==k).sum()) for k in np.unique(blocks)},
    attribution="Layer/expert identity and windows supplied by internal markers.",
    method="For known expert windows: zero commands -> zero tokens; C=3*b -> 32*(b-1)+1 through 32*b tokens.")
(root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
(root/"completion_events.json").write_text(json.dumps(events))
palette=["#eeeeee","#c6dfef","#80b8da","#4091c6","#226ba4","#164b7b","#623a8a","#922f83","#b02361"]
cmap=ListedColormap(palette)
norm=BoundaryNorm(np.arange(-.5,9),len(palette))
x=np.arange(16)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(3,1,figsize=(14,12),gridspec_kw={"height_ratios":[1,1.3,2]})
fig.suptitle("Kernel counts bound expert token loads: Phi prefill on AMD XDNA1",
    fontsize=17,fontweight="bold",x=.08,ha="left",y=.98)
fig.text(.08,.935,f"256 input tokens | one unmitigated prefill | {observed:,} observed NPU commands | {queries:,} queries | 0 errors",
    color="#526177",fontsize=11)
axes[0].bar(x-.18,counts[0,:,0],width=.36,color="#008cc2",label="gate + up kernels (context 1)")
axes[0].bar(x+.18,counts[0,:,1],width=.36,color="#ed8730",label="down kernels (context 2)")
axes[0].set_ylabel("Observed kernels")
axes[0].set_ylim(0,counts[0].max()+1.4)
axes[0].set_title("Layer 0: commands counted in aligned expert windows",loc="left")
axes[0].legend(ncol=2,frameon=False,loc="upper right")
for i in x:
    axes[1].bar(i,upper[0,i]-lower[0,i],bottom=lower[0,i],width=.65,
        color=cmap(norm(blocks[0,i])),edgecolor="#62788d",lw=.6)
    axes[1].hlines([lower[0,i],upper[0,i]],i-.33,i+.33,color="#62788d",lw=.6)
axes[1].scatter(x,actual[0],s=16,color="#c34b32",zorder=3,label="Actual tokens (internal validation)")
axes[1].set_ylabel("Tokens assigned to expert")
axes[1].set_title("Layer 0: shaded intervals from command counts; dots show recorded true loads",loc="left")
axes[1].legend(frameon=False,loc="upper right")
axes[1].set_ylim(0,max(upper[0])+32)
axes[1].set_yticks(np.arange(0,max(upper[0])+33,32))
for target in axes[:2]:
    target.set_xlim(-.65,15.65);target.set_xticks(x);target.grid(axis="y",alpha=.2)
axes[1].set_xlabel("Expert index")
im=axes[2].imshow(blocks,cmap=cmap,norm=norm,aspect="auto",interpolation="nearest")
axes[2].set_xlabel("Expert index");axes[2].set_ylabel("Layer index")
axes[2].set_xticks(x);axes[2].set_yticks(np.arange(32))
axes[2].set_title("All 32 layers: token-load ranges from counts in each aligned expert window",loc="left")
bar=fig.colorbar(im,ax=axes[2],ticks=np.arange(9),pad=.015,fraction=.025)
bar.set_ticklabels(["0"]+[f"{32*(b-1)+1}–{32*b}" for b in range(1,9)])
bar.set_label("Token interval")
fig.text(.08,.037,"C kernels per expert -> b = C / 3 blocks -> 32(b−1)+1 to 32b tokens; C=0 gives 0 tokens.",fontsize=11)
fig.text(.08,.018,"Markers supply expert identity/boundaries. Layer 31 FFN computes only the final position (llama.cpp output pruning).",color="#526177",fontsize=10)
fig.subplots_adjust(left=.08,right=.90,top=.88,bottom=.10,hspace=.42)
fig.savefig(root/"token_ranges.png",dpi=165)
print(json.dumps(summary,indent=2))
print("LAYER 0",json.dumps([r for r in rows if r["layer"]==0]))
