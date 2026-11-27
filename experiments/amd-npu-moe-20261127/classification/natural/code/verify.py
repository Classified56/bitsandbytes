"""Independently replay saved classifiers and verify all reported test metrics."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
parser=argparse.ArgumentParser()
parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
args=parser.parse_args()
root=args.root
out=root/"ground-truth"
data=json.loads((root/"dataset.json").read_text())
digest=hashlib.sha256((root/"dataset.json").read_bytes()).hexdigest()
report=json.loads((out/"classification.json").read_text())
assert len(report["results"])==20
question_sets={split:{r["question"] for r in data if r["split"]==split}
    for split in ("train","dev","test")}
assert not (question_sets["train"] & question_sets["test"])
assert not (question_sets["train"] & question_sets["dev"])
assert not (question_sets["dev"] & question_sets["test"])
for model in ("granite","phi"):
    records=[json.loads(line) for line in (out/f"{model}.jsonl").read_text().splitlines()]
    assert len({tuple(r[f"{model}_input_ids"]) for r in data})==len(data)
    arrays=np.load(out/f"{model}-features.npz")
    assert np.array_equal(arrays["actual_tokens"],np.array([r["counts"] for r in records]))
predictions=list(csv.DictReader((out/"test_predictions.csv").open()))
assert len(predictions)==20*sum(r["split"]=="test" for r in data)
for r in report["results"]:
    arrays=np.load(out/f'{r["model"]}-features.npz')
    key="actual_tokens" if r["feature"]=="exact_tokens" else "theoretical_kernel_counts"
    x=torch.tensor(arrays[key].reshape(len(data),-1),dtype=torch.float32)
    loaded=torch.load(out/f'{r["model"]}-{r["feature"]}-seed{r["seed"]}.pt',weights_only=True)
    assert loaded["dataset_sha256"]==digest
    network=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,report["classes"]))
    network.load_state_dict(loaded["state_dict"])
    network.eval()
    with torch.no_grad():
        pred=network((x-loaded["mean"])/loaded["sd"]).argmax(dim=1).numpy()
    test=arrays["test_indices"]
    y=arrays["labels"]
    assert int((pred[test]==y[test]).sum())==r["test_correct"]
    selected=[p for p in predictions if p["model"]==r["model"] and p["feature"]==r["feature"] and int(p["seed"])==r["seed"]]
    assert {p["sample_id"] for p in selected}=={data[i]["id"] for i in test}
    lookup={p["sample_id"]:int(p["prediction"]) for p in selected}
    assert all(lookup[data[i]["id"]]==int(pred[i]) for i in test)
    factor=2 if r["model"]=="granite" else 3
    assert np.array_equal(arrays["theoretical_kernel_counts"],factor*((arrays["actual_tokens"]+31)//32))
check=dict(status="PASS",classifiers_replayed=20,held_out_predictions=len(predictions),
    dataset_sha256=digest,checks=["Unique tokenized inputs","Training/test question separation",
        "Saved classifier prediction replay","Exact token-to-kernel mapping",
        "Reported correct counts versus predictions"])
(out/"verification.json").write_text(json.dumps(check,indent=2)+"\n")
print(json.dumps(check,indent=2))
