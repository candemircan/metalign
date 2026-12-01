import matplotlib.pyplot as plt
import numpy as np
from fastcore.script import call_parse

BACKBONES = {"siglip2": "SigLIP2", "mae": "MAE", "dinov3": "DINOv3", "clip": "CLIP"}
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
# colours as in bin/plot_behaviour_new_ablations.py: tasks of the CLIP SAE purple (the main meta-learned model), tasks of the DINOv3 SAE blue
SETUPS = {"main": ("CLIP SAE tasks", C[1], "o"), "dinosae": ("DINOv3 SAE tasks", C[6], "s")}

def decile_stats(overlap, gain, n=10):
    "Mean and SEM of the gain within each overlap decile (equal-count bins); non-finite overlap dropped."
    ok = np.isfinite(overlap) & np.isfinite(gain); overlap, gain = overlap[ok], gain[ok]
    b = np.digitize(overlap, np.quantile(overlap, np.linspace(0, 1, n + 1)[1:-1]))
    return np.array([gain[b == i].mean() for i in range(n)]), np.array([gain[b == i].std() / np.sqrt((b == i).sum()) for i in range(n)])

@call_parse
def main(
    setups: str = "main,dinosae",  # comma-separated meta-learner setups, one line each
):
    "Per-concept gain of meta over base in the match to human similarity, by decile of how well the training tasks alone match humans."
    x = np.arange(1, 11)
    fig, axes = plt.subplots(1, len(BACKBONES), figsize=(16, 4), sharey=True)
    for s in setups.split(","):
        d = np.load(f"data/evals/f2_overlap_{s}.npz"); label, color, marker = SETUPS[s]
        for ax, bb in zip(axes, BACKBONES):
            m, e = decile_stats(d["overlap_sem"], d[bb])
            ax.errorbar(x, m, yerr=e, color=color, marker=marker, ms=7, lw=2, capsize=3, markeredgecolor="black", markeredgewidth=1, alpha=0.9, label=label)
    for ax, bb in zip(axes, BACKBONES):
        ax.axhline(0, color="grey", linewidth=0.6); ax.set_title(BACKBONES[bb]); ax.set_xticks(x)
        ax.set_xlabel("Decile of the match between\ntraining tasks and human similarity")
    axes[0].set_ylabel("Gain in match to human similarity\n(meta-learned $-$ base)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ["png", "pdf", "svg"]: fig.savefig(f"figures/f2_overlap_deciles_sem.{ext}", bbox_inches="tight")
    print("saved figures/f2_overlap_deciles_sem.{png,pdf,svg}")
