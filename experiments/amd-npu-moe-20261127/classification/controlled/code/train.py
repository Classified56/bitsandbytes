"""Validation-only task calibration and a single selected held-out evaluation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

p=argparse.ArgumentParser()
p.add_argument("phase",choices=["calibrate","evaluate"])
p.add_argument("--models",nargs="+",default=["granite","phi"])
p.add_argument("--budgets",nargs="+",type=int,default=[0,16,64])
a=p.parse_args()
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1]
order=json.loads((root/"class_order.json").read_text())
def load(budget,model,limits,test=False):
    data=json.loads((root/f"budget{budget}/dataset.json").read_text())
    folder=root/f"budget{budget}/ground-truth"
    records=[json.loads(line) for line in (folder/f"{model}-calibration.jsonl").read_text().splitlines()]
    lookup_data={r["id"]:r for r in data}
    assert len(records)==1600 and all(lookup_data[record["id"]]["split"]!="test" for record in records)
    if test:
        records += [json.loads(line) for line in (folder/f"{model}-test.jsonl").read_text().splitlines()]
    lookup={r["id"]:r["counts"] for r in records}
    mapping={old:new for new,old in enumerate(order[:limits])}
    selected=[r for r in data if r["label"] in mapping and r["id"] in lookup]
    x=np.array([lookup[r["id"]] for r in selected],dtype=np.float32).reshape(len(selected),-1)
    y=np.array([mapping[r["label"]] for r in selected])
    return selected,x,y
def fit(rows,x,y,model,budget,limit,feature,seed):
    target=root/"classifiers"/f"{model}-b{budget}-c{limit}-{feature}-s{seed}.pt"
    target.parent.mkdir(exist_ok=True)
    indices={s:np.array([i for i,r in enumerate(rows) if r["split"]==s]) for s in ("train","dev","test")}
    tr,dev=indices["train"],indices["dev"]
    if target.exists():
        saved=torch.load(target,weights_only=True)
        return saved
    mean=x[tr].mean(0);sd=x[tr].std(0);sd[sd<1e-6]=1
    z=torch.tensor((x-mean)/sd);labels=torch.tensor(y)
    torch.manual_seed(seed)
    network=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,limit))
    optimizer=torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=.01)
    best=float("inf");state=None;best_epoch=None
    for epoch in range(300):
        network.train();optimizer.zero_grad()
        loss=nn.functional.cross_entropy(network(z[tr]),labels[tr])
        loss.backward();optimizer.step()
        network.eval()
        with torch.no_grad():
            value=nn.functional.cross_entropy(network(z[dev]),labels[dev]).item()
        if value<best:
            best=value;state=copy.deepcopy(network.state_dict());best_epoch=epoch+1
    network.load_state_dict(state);network.eval()
    with torch.no_grad():
        prediction=network(z[dev]).argmax(1)
    saved=dict(state=state,mean=torch.tensor(mean),sd=torch.tensor(sd),seed=seed,
        epoch=best_epoch,dev_accuracy=float((prediction==labels[dev]).float().mean()),
        dev_loss=best,feature=feature,classes=limit,reference_words=budget,model=model,
        dataset_sha256=hashlib.sha256((root/f"budget{budget}/dataset.json").read_bytes()).hexdigest())
    torch.save(saved,target)
    return saved

if a.phase=="calibrate":
    path=root/"calibration.json"
    metrics=json.loads(path.read_text()) if path.exists() else []
    metrics=[m for m in metrics if not (m["model"] in a.models and m["reference_words"] in a.budgets)]
    for model in a.models:
        for budget in a.budgets:
            for limit in (32,64,100):
                rows,x,y=load(budget,model,limit)
                scores=[]
                for seed in range(3):
                    r=fit(rows,x,y,model,budget,limit,"exact",seed)
                    scores.append(r["dev_accuracy"]*100)
                item=dict(model=model,reference_words=budget,classes=limit,
                    dev_mean_pct=float(np.mean(scores)),dev_seed_accuracies=scores)
                metrics.append(item);print(json.dumps(item),flush=True)
                path.write_text(json.dumps(metrics,indent=2)+"\n")
    configs=[]
    for budget in (0,16,64):
        for limit in (32,64,100):
            items=[r for r in metrics if r["reference_words"]==budget and r["classes"]==limit]
            if len(items)==2:
                configs.append(dict(reference_words=budget,classes=limit,
                    dev_accuracies={r["model"]:r["dev_mean_pct"] for r in items},
                    objective=float(np.mean([abs(r["dev_mean_pct"]-90) for r in items]))))
    if len(configs)==9:
        chosen=min(configs,key=lambda r:(r["objective"],-r["classes"],-r["reference_words"]))
        chosen["source_labels"]=order[:chosen["classes"]]
        chosen["criterion"]="Mean absolute distance from 90% validation exact-load accuracy across two models"
        chosen["test_evaluated_at_selection"]=False
        (root/"selection.json").write_text(json.dumps(chosen,indent=2)+"\n")
        print("SELECTED",json.dumps(chosen),flush=True)
else:
    selection=json.loads((root/"selection.json").read_text())
    budget,limit=selection["reference_words"],selection["classes"]
    results=[];predictions=[]
    for model,factor in (("granite",2),("phi",3)):
        rows,actual,y=load(budget,model,limit,test=True)
        assert len(rows)==limit*20
        test=np.array([i for i,r in enumerate(rows) if r["split"]=="test"])
        for feature,x in [("exact",actual),("ideal_kernels",factor*np.ceil(actual/32))]:
            for seed in range(5):
                saved=fit(rows,x,y,model,budget,limit,feature,seed)
                network=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,limit))
                network.load_state_dict(saved["state"]);network.eval()
                with torch.no_grad():
                    pred=network((torch.tensor(x)-saved["mean"])/saved["sd"]).argmax(1).numpy()
                record=dict(model=model,feature=feature,seed=seed,
                    test_accuracy_pct=float((pred[test]==y[test]).mean()*100),
                    correct=int((pred[test]==y[test]).sum()),total=len(test),
                    dev_accuracy_pct=saved["dev_accuracy"]*100,selected_epoch=saved["epoch"])
                results.append(record)
                predictions.extend(dict(model=model,feature=feature,seed=seed,id=rows[i]["id"],
                    truth=int(y[i]),prediction=int(pred[i])) for i in test)
                print(json.dumps(record),flush=True)
    (root/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    (root/"test_predictions.json").write_text(json.dumps(predictions,indent=2)+"\n")
