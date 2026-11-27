"""Summarize the validation-selected controlled task and its held-out results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
selection=json.loads((root/"selection.json").read_text())
results=json.loads((root/"results.json").read_text())
calibration=json.loads((root/"calibration.json").read_text())
classes=selection["classes"];budget=selection["reference_words"]
data=json.loads((root/f"budget{budget}/dataset.json").read_text())
chosen=[r for r in data if r["label"] in selection["source_labels"]]
mapping={old:new for new,old in enumerate(selection["source_labels"])}
for row in chosen:
    row["source_label"]=row["label"]
    row["label"]=mapping[row["label"]]
(root/"selected_dataset.json").write_text(json.dumps(chosen,indent=2)+"\n")
summary=[]
lines=["Validation-calibrated controlled medical prompt classification",
    "Classes Samples Tokens Train Dev Test Chance_pct",
    f"{classes:<8}{classes*20:<8}256    {classes*12:<6}{classes*4:<4}{classes*4:<5}{100/classes:.3f}",
    "",
    "Model    Exact_mean_pct Exact_SD_pp Kernels_mean_pct Kernels_SD_pp Drop_pp"]
for model in ["granite","phi"]:
    exact=np.array([r["test_accuracy_pct"] for r in results if r["model"]==model and r["feature"]=="exact"])
    kernels=np.array([r["test_accuracy_pct"] for r in results if r["model"]==model and r["feature"]=="ideal_kernels"])
    row=dict(model=model,exact_mean_pct=float(exact.mean()),exact_sd_pp=float(exact.std(ddof=1)),
        kernel_mean_pct=float(kernels.mean()),kernel_sd_pp=float(kernels.std(ddof=1)),
        drop_pp=float(exact.mean()-kernels.mean()))
    summary.append(row)
    lines.append(f'{model:9}{exact.mean():14.2f}{exact.std(ddof=1):12.2f}{kernels.mean():17.2f}{kernels.std(ddof=1):14.2f}{row["drop_pp"]:8.2f}')
lines+=["","Validation exact-load means used for selection (3 seeds):",
    "Granite 90.365%; Phi 88.542%.",
    "Held-out results above use 5 training seeds.",
    "Kernel counts are ideal transforms of routing ground truth.",
    "",
    "Validation calibration grid (exact-load accuracy, mean %)",
    "Reference_words Classes Granite Phi"]
for b in (0,16,64):
    for c in (32,64,100):
        values={r["model"]:r["dev_mean_pct"] for r in calibration if r["reference_words"]==b and r["classes"]==c}
        lines.append(f'{b:<16}{c:<8}{values["granite"]:7.2f}{values["phi"]:8.2f}')
(root/"FINAL_RESULTS.txt").write_text("\n".join(lines)+"\n")
(root/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(9,5.5))
for j,(feature,label,color) in enumerate([("exact","Exact expert token counts","#008cc2"),
    ("kernel","Ideal kernel counts","#ed8730")]):
    x=np.arange(2)+(j-.5)*.3
    means=[r[f"{feature}_mean_pct"] for r in summary]
    sd=[r[f"{feature}_sd_pp"] for r in summary]
    ax.bar(x,means,width=.28,color=color,yerr=sd,capsize=4,label=label)
    for px,v,error in zip(x,means,sd):
        ax.text(px,v+error+3,f"{v:.2f}%",ha="center",fontsize=11)
ax.axhline(100/classes,color="#768599",ls="--",lw=1,label=f"Chance ({100/classes:.3f}%)")
ax.set_xticks([0,1],["Granite 3.1 1B-A400M","Phi-mini-MoE"])
ax.set_ylabel("Held-out topic classification accuracy (%)");ax.set_ylim(0,110)
ax.grid(axis="y",alpha=.2)
fig.suptitle("Independent test of a validation-calibrated medical prompt task",fontsize=14,fontweight="bold")
fig.text(.11,.88,f"{classes} classes | 256 tokens | {classes*12} train / {classes*4} dev / {classes*4} test | both models BF16",color="#526177",fontsize=11)
fig.legend(*ax.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.09),ncol=2,frameon=False)
fig.text(.11,.025,"Configuration selected using validation exact-load accuracy only. Bars = mean ± SD of 5 training seeds.",
    color="#526177",fontsize=9)
fig.subplots_adjust(left=.11,right=.97,top=.83,bottom=.28)
fig.savefig(root/"classification.png",dpi=180)
print("\n".join(lines[:15]))
