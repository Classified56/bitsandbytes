"""Verify and plot command progress of a single controlled Granite prefill."""
import gzip
import json
from pathlib import Path
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
raw = gzip.decompress((root/"samples.bin.gz").read_bytes())
assert raw[:8] == b"NPUSCA01"
info = json.loads((root/"prefill.json").read_text())
ready = json.loads((root/"ready.json").read_text())
header, context = struct.Struct("<QQiiII"), struct.Struct("<IIIIqQQQQQ")
records = []
previous = {}
context_ids = set()
pos = 8
errors = 0
while pos < len(raw):
    begin,end,rc,err,size,count = header.unpack_from(raw,pos)
    pos += header.size
    errors += rc != 0
    sub_delta = comp_delta = pending = 0
    current = {}
    for _ in range(count):
        cid,col,cols,pad,pid,sub,comp,mig,pre,hwerr = context.unpack_from(raw,pos)
        pos += context.size
        assert pid == info["pid"]
        assert hwerr == 0 and sub >= comp
        key = (pid,cid)
        context_ids.add(key)
        old_sub,old_comp = previous.get(key,(sub,comp))
        assert sub >= old_sub and comp >= old_comp
        sub_delta += sub-old_sub
        comp_delta += comp-old_comp
        pending += sub-comp
        current[key] = (sub,comp)
    records.append((begin,end,rc,count,sub_delta,comp_delta,pending))
    previous = current
assert pos == len(raw)
data = np.array(records,dtype=np.int64)
t0 = data[0,0]
t = (data[:,0]-t0)/1e9
a,b = (info[k]-int(t0) for k in ("begin_ns","end_ns"))
a,b = a/1e9,b/1e9
assert errors == 0
assert data[:,4].sum() == data[:,5].sum() == info["dispatches"]
duration = (data[-1,1]-t0)/1e9
window = (data[:,0]>=info["begin_ns"]) & (data[:,0]<=info["end_ns"])
# Background must have no submissions beyond boundary sampling uncertainty.
assert data[(t<a-.001)|(t>b+.001),4:6].sum() == 0
bins = np.arange(0,duration+.01,.01)
centers = (bins[:-1]+bins[1:])/2
completed,_ = np.histogram(t,bins=bins,weights=data[:,5])
max_pending = np.zeros(len(bins)-1)
np.maximum.at(max_pending,np.clip(np.searchsorted(bins,t,side="right")-1,0,len(max_pending)-1),data[:,6])
summary = dict(samples=len(data),duration_s=float(duration),queries_per_s=len(data)/duration,
    errors=errors,contexts=len(context_ids),prefill_ms=(b-a)*1000,
    submissions=int(data[:,4].sum()),completions=int(data[:,5].sum()),
    max_pending=int(data[:,6].max()),max_ioctl_ms=float((data[:,1]-data[:,0]).max()/1e6),
    median_interval_us=float(np.median(np.diff(data[:,0]))/1000),
    first_token=info["first_token"],pid=info["pid"])
(root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
np.savez_compressed(root/"decoded.npz",data=data)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,axes = plt.subplots(4,1,figsize=(12,9),sharex=True,gridspec_kw={"height_ratios":[1,1.5,1.4,1]})
fig.suptitle("Granite prefill on AMD XDNA1 observed by a separate process",x=.09,y=.985,ha="left",fontsize=16,fontweight="bold")
fig.text(.09,.94,f"51 input tokens | no slotting | {info['dispatches']:,} NPU commands | {summary['prefill_ms']:,.1f} ms prefill\n"
         f"{len(data):,} queries | {summary['queries_per_s']/1000:.1f} kHz achieved | 0 query errors",fontsize=11,color="#526177",va="top")
for ax in axes:
    ax.axvspan(a,b,color="#d9e2ee",alpha=.65,label="Prefill interval")
    ax.grid(axis="y",alpha=.23)
axes[0].plot(t,data[:,3],color="#7945de",lw=1)
axes[0].set_ylabel("Observed\ncontexts")
axes[0].legend(loc="upper right",frameon=False)
axes[1].stairs(completed/.01,bins,color="#008cc2",lw=1)
axes[1].set_ylabel("Completed commands/s\n(10 ms bins)")
axes[2].plot(t,np.cumsum(data[:,4]),label="Submitted",color="#ff8a23",lw=2)
axes[2].plot(t,np.cumsum(data[:,5]),label="Completed",color="#008cc2",lw=1)
axes[2].set_ylabel("Commands since\nmonitor start")
axes[2].legend(loc="upper left",frameon=False,ncol=2)
axes[3].stairs(max_pending,bins,color="#228a7a",lw=1)
axes[3].set_ylabel("Submitted − completed\n(max per 10 ms)")
axes[3].set_xlabel("Seconds since first query (shared CLOCK_MONOTONIC)")
axes[3].set_xlim(0,duration)
fig.text(.09,.025,"Shading uses owned workload timestamps. Driver command counters measure progress, not NPU compute utilization.",fontsize=10,color="#526177")
fig.subplots_adjust(top=.83,bottom=.11,left=.12,right=.98,hspace=.28)
fig.savefig(root/"timeline.png",dpi=170)
fig.savefig(root/"timeline.pdf")
print(json.dumps(summary,indent=2))
