"""Replay selection and all selected-model held-out predictions."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1]
selection=json.loads((root/"selection.json").read_text())
metrics=json.loads((root/"calibration.json").read_text())
assert len(metrics)==18
configs=[]
for budget in (0,16,64):
    for limit in (32,64,100):
        items=[r for r in metrics if r["reference_words"]==budget and r["classes"]==limit]
        assert len(items)==2
        configs.append((np.mean([abs(r["dev_mean_pct"]-90) for r in items]),-limit,-budget))
best=min(configs)
assert (selection["objective"],-selection["classes"],-selection["reference_words"])==best
budget,limit=selection["reference_words"],selection["classes"]
data=json.loads((root/f"budget{budget}/dataset.json").read_text())
chosen=[r for r in data if r["label"] in selection["source_labels"]]
for field in ("template_id","source_question"):
    groups={split:{r[field] for r in chosen if r["split"]==split} for split in ("train","dev","test")}
    assert not (groups["train"]&groups["dev"] or groups["train"]&groups["test"] or groups["dev"]&groups["test"])
for model in ("granite","phi"):
    assert len({tuple(r[f"{model}_input_ids"]) for r in chosen})==len(chosen)
cal_ids={r["id"] for r in data if r["split"]!="test"}
test_ids={r["id"] for r in chosen if r["split"]=="test"}
actual={}
for model in ("granite","phi"):
    folder=root/f"budget{budget}/ground-truth"
    cal=[json.loads(line) for line in (folder/f"{model}-calibration.jsonl").read_text().splitlines()]
    test=[json.loads(line) for line in (folder/f"{model}-test.jsonl").read_text().splitlines()]
    assert {r["id"] for r in cal}==cal_ids
    assert {r["id"] for r in test}==test_ids
    actual[model]={r["id"]:r["counts"] for r in cal+test}
results=json.loads((root/"results.json").read_text())
predictions=json.loads((root/"test_predictions.json").read_text())
mapping={old:new for new,old in enumerate(selection["source_labels"])}
testrows=[r for r in chosen if r["split"]=="test"]
y=np.array([mapping[r["label"]] for r in testrows])
assert len(results)==20 and len(predictions)==20*len(testrows)
for r in results:
    x=np.array([actual[r["model"]][row["id"]] for row in testrows],dtype=np.float32).reshape(len(testrows),-1)
    if r["feature"]=="ideal_kernels":
        x=(2 if r["model"]=="granite" else 3)*np.ceil(x/32)
    checkpoint=root/"classifiers"/f'{r["model"]}-b{budget}-c{limit}-{r["feature"]}-s{r["seed"]}.pt'
    saved=torch.load(checkpoint,weights_only=True)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,limit))
    model.load_state_dict(saved["state"]);model.eval()
    with torch.no_grad():
        predicted=model((torch.tensor(x)-saved["mean"])/saved["sd"]).argmax(1).numpy()
    assert int((predicted==y).sum())==r["correct"]
    old={p["id"]:p["prediction"] for p in predictions
        if p["model"]==r["model"] and p["feature"]==r["feature"] and p["seed"]==r["seed"]}
    assert all(old[row["id"]]==int(pred) for row,pred in zip(testrows,predicted))
report=dict(status="PASS",validation_configurations=9,models=2,
    selected_classes=limit,reference_words=budget,classifiers_replayed=20,
    held_out_predictions_replayed=len(predictions),
    checks=["Validation-only selection replay","No test routes in calibration",
            "Disjoint template and source-question splits","Token prefix uniqueness",
            "Saved-classifier prediction replay"])
(root/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
