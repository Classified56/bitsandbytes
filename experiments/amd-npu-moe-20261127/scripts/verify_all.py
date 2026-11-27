"""Check publication integrity, classifier predictions and observer totals offline."""
from pathlib import Path
import ast
import gzip
import hashlib
import json
import struct
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
steps=[]
manifest=root/"SHA256SUMS.json"
if manifest.exists():
    for name,digest in json.loads(manifest.read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    steps.append({"check":"Publication file hashes","status":"PASS"})
for file in root.rglob("*.py"):
    ast.parse(file.read_text())
steps.append({"check":"Python syntax","status":"PASS"})
commands=[
 ["classification/synthetic/code/verify_results.py"],
 ["classification/natural/code/verify.py"],
 ["classification/natural/code/verify.py","--root",str(root/"classification/natural/subsets/20")],
 ["classification/natural/code/verify.py","--root",str(root/"classification/natural/subsets/50")],
 ["classification/controlled/code/verify.py"],
 ["mitigation/code/verify_scheduler.py"],
 ["mitigation/code/check_budget.py"],
 ["mitigation/code/summarize.py"],
 ["scripts/report.py"]]
for command in commands:
    result=subprocess.run([sys.executable,str(root/command[0]),*command[1:]],
        cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if result.returncode:
        print(result.stdout)
        raise RuntimeError(command)
    steps.append({"check":" ".join(command).replace(str(root)+"/",""),"status":"PASS"})
    print("PASS",command[0],flush=True)
h,c=struct.Struct("<QQiiII"),struct.Struct("<IIIIqQQQQQ")
cases=[
 ("traces/granite-51-activity",1474),("traces/granite-51-detail",1474),
 ("traces/granite-256",3782),("traces/phi-256",2211),
 ("mitigation/trace",16714),("mitigation/phi-trace",3852)]
for folder,expected in cases:
    raw=gzip.decompress((root/folder/"samples.bin.gz").read_bytes())
    assert raw[:8]==b"NPUSCA01"
    pos=8
    previous={}
    owners=set()
    total=0
    while pos<len(raw):
        begin,end,rc,err,size,nctx=h.unpack_from(raw,pos)
        pos+=h.size
        assert rc==0
        for _ in range(nctx):
            cid,col,cols,pad,pid,sub,comp,mig,pre,errors=c.unpack_from(raw,pos)
            pos+=c.size
            assert errors==0
            owners.add(pid)
            old=previous.get(cid,comp)
            assert comp>=old
            total+=comp-old
            previous[cid]=comp
    assert pos==len(raw) and len(owners)==1 and total==expected,(folder,total)
    steps.append({"check":folder+" raw completion increments","status":"PASS","commands":total})
    print("PASS",folder,"commands",total,flush=True)
# Bound records are independently checked against actual loads.
import csv
for folder in ["traces/granite-256","traces/phi-256"]:
    with (root/folder/"expert_token_ranges.csv").open() as file:
        for row in csv.DictReader(file):
            truth=int(row["actual_tokens_for_validation"])
            assert int(row["inferred_min_tokens"])<=truth<=int(row["inferred_max_tokens"])
    steps.append({"check":folder+" token intervals","status":"PASS"})
report={"status":"PASS","checks":steps}
(root/"VERIFICATION.json").write_text(json.dumps(report,indent=2)+"\n")
print("All publication verification checks passed")
