"""Export driver counter observation times alongside owned API call markers."""
from pathlib import Path
import collections
import csv
import gzip
import json
import statistics
import struct

root=Path(__file__).resolve().parent
info=json.loads((root/"prefill.json").read_text())
markers=json.loads((root/"markers.json").read_text())
calls=sorted([m for m in markers if m["kind"]=="command"],key=lambda m:m["begin_ns"])
raw=gzip.decompress((root/"samples.bin.gz").read_bytes())
header=struct.Struct("<QQiiII")
context=struct.Struct("<IIIIqQQQQQ")
previous={}
events=collections.defaultdict(dict)
base={}
position=8
while position<len(raw):
    begin,end,rc,err,size,count=header.unpack_from(raw,position)
    position+=header.size
    assert rc==0
    for _ in range(count):
        cid,col,cols,pad,pid,sub,comp,mig,pre,errors=context.unpack_from(raw,position)
        position+=context.size
        assert pid==info["pid"] and errors==0
        if cid not in previous:
            base[cid]=(sub,comp)
        old_sub,old_comp,old_begin=previous.get(cid,(sub,comp,begin))
        for label,value,old,baseline in [
                ("submit",sub,old_sub,base[cid][0]),
                ("complete",comp,old_comp,base[cid][1])]:
            assert value>=old
            for counter in range(old+1,value+1):
                item=events[cid].setdefault(counter-baseline,{})
                item[label+"_lo_ns"]=old_begin
                item[label+"_hi_ns"]=end
                item[label+"_batched_increment"]=value-old
        previous[cid]=(sub,comp,begin)
assert position==len(raw)
by_context=collections.defaultdict(list)
for call in calls:
    cid=1 if call["k"]==1024 else 2
    assert call["n"]==1024 and call["k"] in (512,1024)
    by_context[cid].append(call)
rows=[]
t0=info["begin_ns"]
for cid,commands in sorted(events.items()):
    assert len(commands)==len(by_context[cid])==737
    for ordinal,item in sorted(commands.items()):
        call=by_context[cid][ordinal-1]
        assert item["complete_hi_ns"]>=call["begin_ns"]
        assert item["complete_lo_ns"]<=call["end_ns"]
        # These bounds concern the change in counters, not hardware execution.
        latency_lo=max(0,item["complete_lo_ns"]-item["submit_hi_ns"])/1000
        latency_hi=(item["complete_hi_ns"]-item["submit_lo_ns"])/1000
        row=dict(context_id=cid,command_index=ordinal,
                 submit_first_seen_ms=(item["submit_hi_ns"]-t0)/1e6,
                 complete_first_seen_ms=(item["complete_hi_ns"]-t0)/1e6,
                 counter_elapsed_estimate_us=((item["complete_lo_ns"]+item["complete_hi_ns"])-
                     (item["submit_lo_ns"]+item["submit_hi_ns"]))/2000,
                 counter_elapsed_lower_us=latency_lo,
                 counter_elapsed_upper_us=latency_hi,
                 submit_observation_window_us=(item["submit_hi_ns"]-item["submit_lo_ns"])/1000,
                 complete_observation_window_us=(item["complete_hi_ns"]-item["complete_lo_ns"])/1000,
                 submit_batched_increment=item["submit_batched_increment"],
                 complete_batched_increment=item["complete_batched_increment"],
                 marker_layer=call["layer"],marker_expert=call["expert"],
                 marker_api_start_ms=(call["begin_ns"]-t0)/1e6,
                 marker_api_end_ms=(call["end_ns"]-t0)/1e6,
                 marker_api_elapsed_us=(call["end_ns"]-call["begin_ns"])/1000,
                 configured_M=32,configured_K=call["k"],configured_N=call["n"],
                 marker_real_rows=call["rows"])
        rows.append(row)
rows.sort(key=lambda r:r["submit_first_seen_ms"])
with (root/"kernel_times.csv").open("w") as out:
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary={}
for cid in sorted(events):
    selected=[r for r in rows if r["context_id"]==cid]
    summary[cid]=dict(commands=len(selected),
        counter_elapsed_median_us=statistics.median(r["counter_elapsed_estimate_us"] for r in selected),
        api_elapsed_median_us=statistics.median(r["marker_api_elapsed_us"] for r in selected),
        same_sample_submission_completion=sum(r["counter_elapsed_lower_us"]==0 for r in selected),
        max_observation_window_us=max(max(r["submit_observation_window_us"],r["complete_observation_window_us"]) for r in selected),
        median_submit_observation_window_us=statistics.median(r["submit_observation_window_us"] for r in selected))
(root/"kernel_time_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
for row in rows[:6]:
    print(json.dumps(row))
