"""Plot the paired ground-truth classification comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]/"ground-truth"
report=json.loads((root/"classification.json").read_text())
fig,ax=plt.subplots(figsize=(8,5))
colors=["#008cc2","#ed8730"]
for j,feature in enumerate(["exact_tokens","ideal_kernel_counts"]):
    for i,model in enumerate(["granite","phi"]):
        values=np.array([r["test_accuracy"]*100 for r in report["results"]
            if r["model"]==model and r["feature"]==feature])
        position=i+(j-.5)*.3
        ax.bar(position,values.mean(),width=.28,color=colors[j],
            label=("Exact expert token counts" if j==0 else "Ideal kernel counts") if i==0 else None,
            yerr=values.std(ddof=1),capsize=4)
        ax.scatter(position+np.linspace(-.06,.06,len(values)),values,s=15,color="#303841",zorder=4)
        ax.text(position,min(104,values.max()+4),f"{values.mean():.1f}%",ha="center",fontsize=11)
ax.axhline(1.0,ls="--",color="#68788d",lw=1,label="Chance (1.0%)")
ax.set_xticks([0,1],["Granite 3.1 1B-A400M","Phi-mini-MoE (BF16)"])
ax.set_ylabel("Held-out topic classification accuracy (%)")
ax.set_ylim(0,112)
ax.spines[["right","top"]].set_visible(False)
ax.grid(axis="y",alpha=.2)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,frameon=False)
fig.suptitle("100-class MedQuAD ground-truth classification",fontweight="bold",fontsize=14)
fig.text(.12,.89,"Natural medical questions + reference answers | 256 tokens | 400 train / 200 dev / 200 test",fontsize=10,color="#526177")
fig.text(.12,.02,"Question-disjoint split. Bars = mean of 5 training seeds; dots = individual seeds.\nKernel counts are calculated from routing ground truth; no device trace is used.",
    color="#526177",fontsize=9)
fig.subplots_adjust(top=.83,bottom=.28,left=.12,right=.97)
fig.savefig(root/"classification.png",dpi=180)
