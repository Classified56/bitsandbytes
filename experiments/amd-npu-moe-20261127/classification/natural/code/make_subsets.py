"""Nested class-count diagnostics derived from the frozen 100-class cohort."""
from pathlib import Path
import hashlib
import json
import random
root=Path(__file__).resolve().parents[1]
data=json.loads((root/"dataset.json").read_text())
records={m:[json.loads(line) for line in (root/"ground-truth"/f"{m}.jsonl").read_text().splitlines()]
    for m in ("granite","phi")}
order=list(range(100));random.Random(20261127).shuffle(order)
for n in (20,50):
    dst=root/"subsets"/str(n)
    out=dst/"ground-truth";out.mkdir(parents=True,exist_ok=True)
    mapping={old:new for new,old in enumerate(order[:n])}
    kept=[i for i,r in enumerate(data) if r["label"] in mapping]
    subset=[]
    for i in kept:
        item=dict(data[i],original_label=data[i]["label"],label=mapping[data[i]["label"]])
        subset.append(item)
    (dst/"dataset.json").write_text(json.dumps(subset,indent=2)+"\n")
    for model in records:
        with (out/f"{model}.jsonl").open("w") as file:
            for index,i in enumerate(kept):
                item=dict(records[model][i],source_sample_index=i,sample_index=index)
                file.write(json.dumps(item)+"\n")
    (dst/"SUBSET_MANIFEST.json").write_text(json.dumps(dict(classes=n,source_labels=order[:n],
        selection="Nested seeded shuffle of the frozen 100 source classes, seed 20261127",
        timing="Added as exploratory diagnostics after inspecting the primary 100-class result",
        source_dataset_sha256=hashlib.sha256((root/"dataset.json").read_bytes()).hexdigest(),
        samples=len(subset)),indent=2)+"\n")
