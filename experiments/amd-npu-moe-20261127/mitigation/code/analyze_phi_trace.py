"""Validate Phi's fixed command budget in its independent observer trace."""
from pathlib import Path
import gzip
import json
import struct
root=Path(__file__).resolve().parents[1]/"phi-trace"
record=next(json.loads(s) for s in (root/"case/records.jsonl").read_text().splitlines()
    if not json.loads(s)["warmup"])
pid=json.loads((root/"case/configuration.json").read_text())["pid"]
raw=gzip.decompress((root/"samples.bin.gz").read_bytes())
h,c=struct.Struct("<QQiiII"),struct.Struct("<IIIIqQQQQQ")
pos=8;prev={};totals={};errors=0;merged=0;batches=0
while pos<len(raw):
    begin,end,rc,err,size,n=h.unpack_from(raw,pos)
    pos+=h.size;errors+=rc!=0
    increments=[]
    for _ in range(n):
        cid,col,cols,pad,owner,sub,comp,mig,pre,hwerr=c.unpack_from(raw,pos)
        pos+=c.size
        assert owner==pid and hwerr==0
        old,old_begin=prev.get(cid,(comp,begin))
        if comp>old and old_begin<=record["end_ns"] and end>=record["begin_ns"]:
            increments.append((cid,comp-old))
        prev[cid]=(comp,begin)
    if increments:
        batches+=1
        merged+=sum(delta for _,delta in increments)>1
        for cid,delta in increments:
            totals[cid]=totals.get(cid,0)+delta
        ids=sorted(totals)
        if len(ids)==2:
            assert totals[ids[0]]-totals[ids[1]] in (0,1)
assert pos==len(raw) and errors==0
assert sum(totals.values())==record["npu_dispatches"]==1926
assert sorted(totals.values())==[963,963]
assert [s["commands"] for s in record["layer_stats"]]==[62]*31+[4]
out=dict(query_errors=errors,observed_commands=sum(totals.values()),counts_by_context=totals,
    expected_per_layer_commands=[62]*31+[4],merged_observation_batches=merged,
    order_consistent_with_alternating_projection_calls=True,
    note="Counter updates may coalesce within one query. No exact timestamp/order claim inside a merged batch.")
(root/"verification.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
