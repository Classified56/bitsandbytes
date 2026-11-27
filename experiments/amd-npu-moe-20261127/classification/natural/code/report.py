"""Combine the primary cohort and the retained class-count diagnostics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
cohorts={20:root/"subsets/20",50:root/"subsets/50",100:root}
summary=[]
lines=["MedQuAD ground-truth prompt classification / 256 input tokens",
       "Classes Samples Train Dev Test Chance_pct Status",
       "20      160     80    40  40   5.00       exploratory nested subset",
       "50      400     200   100 100  2.00       exploratory nested subset",
       "100     800     400   200 200  1.00       primary fixed cohort",
       "",
       "Model    Classes Exact_mean_pct Exact_SD_pp Kernel_mean_pct Kernel_SD_pp Drop_pp"]
for model in ["granite","phi"]:
    for n,path in cohorts.items():
        report=json.loads((path/"ground-truth/classification.json").read_text())
        exact=np.array([r["test_accuracy"] for r in report["results"]
            if r["model"]==model and r["feature"]=="exact_tokens"])*100
        kernel=np.array([r["test_accuracy"] for r in report["results"]
            if r["model"]==model and r["feature"]=="ideal_kernel_counts"])*100
        item=dict(model=model,classes=n,exact_mean_pct=float(exact.mean()),
            exact_sd_pp=float(exact.std(ddof=1)),kernel_mean_pct=float(kernel.mean()),
            kernel_sd_pp=float(kernel.std(ddof=1)),drop_pp=float(exact.mean()-kernel.mean()))
        summary.append(item)
        lines.append(f'{model:9}{n:7}{exact.mean():15.2f}{exact.std(ddof=1):12.2f}{kernel.mean():16.2f}{kernel.std(ddof=1):13.2f}{item["drop_pp"]:8.2f}')
lines+=["","Five training seeds; same split and MLP settings for both feature types.",
       "All models are official BF16. Phi differs from the prior Q4_K_M pilot.",
       "Per class: 4 train / 2 dev / 2 test unique questions.",
       "Kernel counts are ideal transforms of routing ground truth, without counter noise."]
(root/"FINAL_RESULTS.txt").write_text("\n".join(lines)+"\n")
(root/"COMPARISON.json").write_text(json.dumps(summary,indent=2)+"\n")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
for ax,model,title in zip(axes,["granite","phi"],["Granite 3.1 1B-A400M (BF16)","Phi-mini-MoE (BF16)"]):
    items=[r for r in summary if r["model"]==model]
    x=[r["classes"] for r in items]
    for feature,label,color in [("exact","Exact expert token counts","#008cc2"),
                                ("kernel","Ideal kernel counts","#ed8730")]:
        ax.errorbar(x,[r[f"{feature}_mean_pct"] for r in items],
            yerr=[r[f"{feature}_sd_pp"] for r in items],marker="o",capsize=4,color=color,label=label)
    ax.plot(x,[100/n for n in x],ls="--",color="#768599",label="Chance")
    ax.set_title(title,fontsize=12)
    ax.set_xticks(x);ax.set_xlabel("Number of classes")
    ax.set_ylim(0,45);ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Held-out topic classification accuracy (%)")
fig.suptitle("Natural medical questions: exact loads versus 32-token load ranges",
    fontsize=14,fontweight="bold")
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.12),ncol=3,frameon=False)
fig.text(.08,.045,"256 tokens; 4 train / 2 dev / 2 test questions per class. Mean ± SD over 5 training seeds.",
    color="#526177",fontsize=10)
fig.text(.08,.008,"100 classes = primary cohort. Nested 20/50-class diagnostics added afterward. GPU routing ground truth only.",
    color="#526177",fontsize=9)
fig.subplots_adjust(top=.82,bottom=.32,left=.08,right=.97,wspace=.12)
fig.savefig(root/"classification_by_classes.png",dpi=180)
print("\n".join(lines))
