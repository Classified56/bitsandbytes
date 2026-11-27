"""Regenerate README figures from archived latency and calibration records."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "semibold",
    "savefig.facecolor": "white",
})


def mitigation_performance():
    records = json.loads((ROOT / "mitigation/results.json").read_text())
    conditions = [("granite", 51), ("granite", 256), ("phi", 51), ("phi", 256)]
    modes = ["baseline", "slots32", "fixed32"]
    names = {"baseline": "Baseline", "slots32": "Randomized 32-token slots",
             "fixed32": "Randomized slots + fixed count"}
    colors = {"baseline": "#64748B", "slots32": "#168AAD", "fixed32": "#D9822B"}
    lookup = {(r["model"], r["length"], r["mode"]): r for r in records}
    assert len(lookup) == 12
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(conditions))
    width = .24
    for offset, mode in enumerate(modes):
        selected = [lookup[model, length, mode] for model, length in conditions]
        positions = x + (offset - 1) * width
        latency = np.array([r["median_ms"] / 1000 for r in selected])
        minimum = np.array([min(r["times_ms"]) / 1000 for r in selected])
        maximum = np.array([max(r["times_ms"]) / 1000 for r in selected])
        bars = axes[0].bar(positions, latency, width, color=colors[mode], zorder=3)
        axes[0].errorbar(positions, latency, yerr=[latency - minimum, maximum - latency],
                         fmt="none", ecolor="#263342", elinewidth=.8, capsize=2, zorder=4)
        for bar, value, high in zip(bars, latency, maximum):
            axes[0].text(bar.get_x() + bar.get_width() / 2, high + .13,
                         f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        overhead = np.array([r["overhead_percent"] for r in selected])
        bars = axes[1].bar(positions, overhead, width, color=colors[mode], zorder=3)
        for bar, value in zip(bars, overhead):
            if mode == "baseline":
                continue
            axes[1].text(bar.get_x() + (bar.get_width() if mode == "slots32" else bar.get_width() / 2),
                         value + (.6 if value >= 0 else -.6), f"{value:+.2f}%",
                         ha="right" if mode == "slots32" else "center",
                         va="bottom" if value >= 0 else "top", fontsize=8, zorder=5)
    labels = [f"{model.capitalize()}\n{length} tokens" for model, length in conditions]
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#E2E8F0", lw=.7, zorder=0)
    axes[0].set_title("Warm prefill latency")
    axes[0].set_ylabel("Seconds to first token")
    axes[0].set_ylim(0, 14)
    axes[1].set_title("Added latency relative to matched baseline")
    axes[1].set_ylabel("Change (%)")
    axes[1].set_ylim(-5, 37)
    axes[1].axhline(0, color="#475569", lw=.8)
    fig.suptitle("AMD XDNA1 mitigation performance", fontsize=17, fontweight="bold", x=.08, ha="left", y=.98)
    fig.legend([Patch(facecolor=colors[m]) for m in modes], [names[m] for m in modes],
               loc="upper center", bbox_to_anchor=(.52, .905), ncol=3, frameon=False)
    fig.text(.08, .075, "Bars: median of 3 timed requests after 1 warmup. Whiskers: observed min-max. Monitoring excluded.",
             fontsize=9, color="#526177")
    fig.text(.08, .035, "Negative overhead is retained as measured; three runs do not establish a speedup.",
             fontsize=9, color="#526177")
    fig.subplots_adjust(left=.075, right=.98, top=.77, bottom=.22, wspace=.23)
    fig.savefig(FIGURES / "mitigation-performance.png", dpi=180)
    plt.close(fig)


def calibration_grid():
    records = json.loads((ROOT / "classification/controlled/calibration.json").read_text())
    selection = json.loads((ROOT / "classification/controlled/selection.json").read_text())
    class_counts = [32, 64, 100]
    reference_words = [0, 16, 64]
    assert len(records) == 18
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), sharey=True)
    selected_column = class_counts.index(selection["classes"])
    selected_row = reference_words.index(selection["reference_words"])
    for ax, model in zip(axes, ["granite", "phi"]):
        values = np.array([[next(r["dev_mean_pct"] for r in records
                                if r["model"] == model and r["classes"] == classes
                                and r["reference_words"] == words)
                            for classes in class_counts] for words in reference_words])
        im = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{values[i, j]:.2f}%", ha="center", va="center",
                        color="white" if values[i, j] >= 60 else "#152536", fontsize=12)
        ax.add_patch(Rectangle((selected_column - .49, selected_row - .49), .98, .98,
                               fill=False, edgecolor="#F5A623", linewidth=3.5))
        ax.set_xticks(range(3), class_counts)
        ax.set_yticks(range(3), reference_words)
        ax.set_xlabel("Number of classes")
        ax.set_title(model.capitalize(), fontsize=13)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Reference-answer words")
    color_ax = fig.add_axes([.91, .24, .018, .53])
    fig.colorbar(im, cax=color_ax, label="Validation exact-load accuracy (%)")
    fig.suptitle("Controlled medical task: validation calibration", fontsize=16,
                 fontweight="bold", x=.08, ha="left", y=.98)
    fig.text(.08, .87, "Cell values: mean accuracy over 3 training seeds. Orange border: shared selected configuration.",
             fontsize=10, color="#526177")
    fig.text(.08, .105, "Selection used distance from 90% validation exact-load accuracy across both models.",
             fontsize=9, color="#526177")
    fig.text(.08, .06, "Held-out test outcomes and ideal-kernel outcomes were excluded from task selection.",
             fontsize=9, color="#526177")
    fig.subplots_adjust(left=.09, right=.87, top=.77, bottom=.24, wspace=.15)
    fig.savefig(FIGURES / "calibration-grid.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    mitigation_performance()
    calibration_grid()
    print("Regenerated mitigation-performance.png and calibration-grid.png")
