"""Compare exact routing loads and ideal 32-row kernel counts on fixed splits."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn

parser=argparse.ArgumentParser()
parser.add_argument("--models",nargs="+",choices=["granite","phi"],default=["granite","phi"])
args=parser.parse_args()
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1]
data=json.loads((root/"dataset.json").read_text())
split={name:np.array([i for i,r in enumerate(data) if r["split"]==name]) for name in ("train","dev","test")}
assert all(len({data[i]["template_id"] for i in split[a]} &
    {data[i]["template_id"] for i in split[b]})==0 for a,b in [("train","dev"),("train","test"),("dev","test")])
y=torch.tensor([r["label"] for r in data])
out=root/"ground-truth"
previous=out/"classification.json"
results=json.loads(previous.read_text())["results"] if previous.exists() else []
results=[r for r in results if r["model"] not in args.models]
predictions_path=out/"test_predictions.csv"
all_predictions=list(csv.DictReader(predictions_path.open())) if predictions_path.exists() else []
all_predictions=[r for r in all_predictions if r["model"] not in args.models]
for model,layers,experts,factor in [("granite",24,32,2),("phi",32,16,3)]:
    if model not in args.models:
        continue
    path=out/f"{model}.jsonl"
    records=[json.loads(line) for line in path.read_text().splitlines()]
    assert [r["sample_index"] for r in records]==list(range(len(data)))
    actual=np.array([r["counts"] for r in records],dtype=np.int32)
    assert actual.shape==(160,layers,experts)
    ids=[r["input_ids"] for r in records]
    assert all(len(row)==256 for row in ids)
    assert len({tuple(row) for row in ids})==len(data),"Tokenization introduced duplicate inputs"
    if model=="granite":
        assert (actual.sum(axis=2)==2048).all()
    else:
        assert (actual[:,:31].sum(axis=2)==512).all()
        assert (actual[:,31].sum(axis=1)==2).all()
    kernels=factor*((actual+31)//32)
    np.savez_compressed(out/f"{model}-features.npz",actual_tokens=actual,
        theoretical_kernel_counts=kernels,labels=y.numpy(),
        train_indices=split["train"],dev_indices=split["dev"],test_indices=split["test"])
    for name,feature in [("exact_tokens",actual),("ideal_kernel_counts",kernels)]:
        x=feature.reshape(160,-1).astype(np.float32)
        mean=x[split["train"]].mean(axis=0)
        sd=x[split["train"]].std(axis=0)
        sd[sd<1e-6]=1
        x=torch.from_numpy((x-mean)/sd)
        tr,dev,test=(torch.tensor(split[s]) for s in ("train","dev","test"))
        for seed in range(5):
            torch.manual_seed(seed)
            network=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,8))
            optimizer=torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=.01)
            best_loss=float("inf");best_epoch=None;state=None
            for epoch in range(300):
                network.train()
                optimizer.zero_grad()
                logits=network(x[tr])
                loss=nn.functional.cross_entropy(logits,y[tr])
                loss.backward();optimizer.step()
                network.eval()
                with torch.no_grad():
                    val_loss=nn.functional.cross_entropy(network(x[dev]),y[dev]).item()
                if val_loss<best_loss:
                    best_loss=val_loss;best_epoch=epoch+1
                    state=copy.deepcopy(network.state_dict())
            network.load_state_dict(state)
            network.eval()
            with torch.no_grad():
                predicted=network(x).argmax(dim=1)
            conf=np.zeros((8,8),dtype=int)
            for truth,pred in zip(y[test].tolist(),predicted[test].tolist()):
                conf[truth,pred]+=1
            record=dict(model=model,feature=name,seed=seed,selected_epoch=best_epoch,
                train_accuracy=float((predicted[tr]==y[tr]).float().mean()),
                dev_accuracy=float((predicted[dev]==y[dev]).float().mean()),
                test_accuracy=float((predicted[test]==y[test]).float().mean()),
                test_correct=int((predicted[test]==y[test]).sum()),test_total=len(test),
                balanced_accuracy=float(np.mean(np.diag(conf)/conf.sum(axis=1))),
                confusion_matrix=conf.tolist(),best_dev_cross_entropy=best_loss)
            results.append(record)
            for i in test.tolist():
                all_predictions.append(dict(model=model,feature=name,seed=seed,sample_id=data[i]["id"],
                    truth=data[i]["label"],prediction=int(predicted[i])))
            torch.save(dict(state_dict=state,mean=torch.from_numpy(mean),sd=torch.from_numpy(sd),seed=seed,epoch=best_epoch,
                dataset_sha256=hashlib.sha256((root/"dataset.json").read_bytes()).hexdigest()),
                out/f"{model}-{name}-seed{seed}.pt")
            print(json.dumps(record),flush=True)
report=dict(task="Ground-truth synthetic medical-topic classification",input_tokens=256,
    classes=8,train=96,dev=32,test=32,split_unit="template identity",
    baseline_accuracy=.125,seeds=list(range(5)),epochs=300,hidden_units=64,
    optimizer="AdamW",learning_rate=.001,weight_decay=.01,
    feature_scaling="Training-set mean and standard deviation per feature",
    selection="Lowest validation cross entropy; test not used for checkpoint selection",
    theoretical_kernels="Granite: 2*ceil(tokens/32); Phi: 3*ceil(tokens/32)",
    results=results)
(out/"classification.json").write_text(json.dumps(report,indent=2)+"\n")
with (out/"test_predictions.csv").open("w") as file:
    writer=csv.DictWriter(file,fieldnames=list(all_predictions[0]));writer.writeheader();writer.writerows(all_predictions)
lines=["Ground-truth prompt classification / synthetic medical educational topics",
       "Classes  Tokens/model  Train  Dev  Test  Templates(train/dev/test)  Chance",
       "8        256           96     32   32    12 / 4 / 4                 12.50%",
       "",
       "MLP hidden=64; 5 seeds; checkpoint selected by validation loss.",
       "Model     Features              Mean_Top1_pct  SD_pp   Seed0_correct/test"]
for model in ("granite","phi"):
    for feature in ("exact_tokens","ideal_kernel_counts"):
        items=[r for r in results if r["model"]==model and r["feature"]==feature]
        if not items:
            continue
        accuracies=np.array([r["test_accuracy"] for r in items])*100
        seed0=items[0]
        lines.append(f'{model:10}{feature:23}{accuracies.mean():13.2f}{accuracies.std(ddof=1):8.2f}   {seed0["test_correct"]}/{seed0["test_total"]}')
lines+=["","SD describes training-seed variation on the same small held-out test set.",
    "Kernel features are calculated from ground truth. No NPU trace or counter noise is used."]
(out/"FINAL_RESULTS.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
