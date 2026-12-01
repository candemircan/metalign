"""Repeated-stimulus RSA figures: per-ROI Spearman rho for one dataset, one figure per (SAE, threshold, dataset).

main: rows = ROI groups, cols = backbones; bars are base / multitask / meta (dino: base / meta (DINO SAE)).
Significance: within-subject label-permutation p (per subject), Fisher-combined across subjects, BH-corrected across the
12 ROIs of a backbone: meta-vs-base (stars) and meta-vs-multitask (daggers), marked only where meta is higher.
supp: one panel per ROI, x = backbones; bars are meta and the controls; an asterisk marks a control that is above meta (same test, p < .05).
The noise ceiling is a hatched band.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from eval_brain_rsa import th_suffix
from fastcore.script import call_parse

from metalign.utils import fdr_bh, fisher_pval

EVALS = Path("data/evals/brain_rsa")
ROI_GROUPS = {"Early visual": ["V1", "V2", "V3", "hV4"], "Body- and face-selective": ["EBA", "FFA", "OFA", "STS"],
              "Object- and scene-selective": ["LOC", "PPA", "RSC", "TOS"]}
BACKBONES = ["siglip2", "mae", "dinov3", "clip"]
BACKBONE_LABELS = {"clip": "CLIP", "dinov3": "DINOv3", "mae": "MAE", "siglip2": "SigLIP2"}

# per SAE source: primary bars, meta tag, control bars, and the two significance families
SAE = {
    "clip": {"meta": "main",    "bars": ["base", "tefull", "main"],  "controls": ["saedirect", "probe", "nearestconcept", "pca", "whiten", "randproj"],
             "star": "main_base", "dagger": "main_tefull"},
    "dino": {"meta": "dinosae", "bars": ["base", "dinosae"],         "controls": ["pca", "whiten", "randproj"],
             "star": "dinosae_base", "dagger": None},
}
BAR_LABELS = {"base": "base", "tefull": "multitask", "main": "meta-learned", "dinosae": "meta-learned (DINOv3 SAE tasks)",
              "pca": "PCA", "whiten": "whitening", "randproj": "random projection", "probe": "linear probe", "nearestconcept": "nearest concept",
              "saedirect": "SAE latents"}
# colours as in the behaviour figures: base red, meta-learned purple, multitask magenta; the other setups take the rest of the matplotlibrc cycle
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
BAR_COLORS = {"base": C[0], "main": C[1], "tefull": C[7], "dinosae": C[6], "probe": C[2], "nearestconcept": C[3], "pca": C[4], "whiten": C[5],
              "randproj": C[6], "saedirect": "0.45"}

def _stars(p): return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
def _daggers(p): return "†††" if p < .001 else "††" if p < .01 else "†" if p < .05 else ""

def subplot(ax, cells, labels, bars, dots, p_st, p_dg, meta, p_bar=None):
    """Draw one panel of grouped bars with ceiling bands.

    Args:
        ax (matplotlib.axes.Axes): target axes.
        cells (list[dict]): one ROI result per x position (keys rho, rho_ci, ceiling, subjects).
        labels (list[str]): x tick labels, one per cell.
        bars (list[str]): setup tags, one bar each per cell.
        dots (bool): draw the subjects as connected dots.
        p_st (list[float]): corrected p of the star family per cell (1 where there is no mark).
        p_dg (list[float]): corrected p of the dagger family per cell (1 where there is no mark).
        meta (str): setup tag whose colour the daggers take.
        p_bar (dict): setup tag -> corrected p per cell; a bar with p < .05 gets an asterisk.
    """
    width = 0.8 / len(bars)
    for i, d in enumerate(cells):
        lo, hi = d["ceiling"]
        ax.add_patch(plt.Rectangle((i - 0.4, lo), 0.8, hi - lo, facecolor="none", edgecolor="0.6", hatch="////", lw=0, zorder=0))
        top = hi
        subj = {j: [] for j in range(len(d["subjects"]))}
        for si, setup in enumerate(bars):
            x   = i + (si - (len(bars) - 1) / 2) * width
            rho = d["rho"][setup]
            ax.bar(x, rho.mean(), width=width * 0.95, color=BAR_COLORS[setup], edgecolor="black", linewidth=0.8,
                   alpha=0.85, zorder=1, label=BAR_LABELS[setup] if i == 0 else None)
            clo, chi = d["rho_ci"][setup]
            ax.plot([x, x], [clo, chi], color="black", linewidth=0.9, zorder=3)
            top = max(top, chi, rho.max())
            if p_bar and setup in p_bar and p_bar[setup][i] < .05: ax.text(x, chi, "*", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BAR_COLORS[setup])
            for j in range(len(d["subjects"])): subj[j].append((x, rho[j]))
        for xy in (subj.values() if dots else []):
            xs, ys = zip(*xy)
            ax.plot(xs, ys, color="black", linewidth=0.5, alpha=0.5, zorder=4)
            ax.scatter(xs, ys, s=7, color="0.3", edgecolor="black", linewidth=0.3, zorder=5)
        s = _stars(p_st[i]); g = _daggers(p_dg[i])
        if s: ax.text(i, top + 0.015, s, ha="center", va="bottom", fontsize=8, fontweight="bold")
        if g: ax.text(i, top + 0.06, g, ha="center", va="bottom", fontsize=7, color=BAR_COLORS[meta])
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels(labels)
    sns.despine(ax=ax)

def corrected(res, name, a, b):
    "BH-corrected Fisher p of comparison `name` per ROI of one backbone, set to 1 where setup `a` is not above setup `b`."
    p = fdr_bh({r: fisher_pval(d["p_subj"][name]) for r, d in res["rois"].items()})
    return {r: p[r] if (d["rho"][a] - d["rho"][b]).mean() > 0 else 1 for r, d in res["rois"].items()}

@call_parse
def main(
    sae: str = "clip",          # SAE task source: clip (main) or dino (dinosae)
    threshold: float = 0.1429,  # ncsnr threshold; th2 primary
    stimuli: str = "max",       # laion stimulus set (max/shared)
    kind: str = "main",         # main: base/multitask/meta with significance; supp: meta vs controls, marking the controls above meta
    centre: bool = False,       # read the centred-rep runs (eval_brain_rsa --centre); names gain a _c suffix
    dataset: str = "laion",     # laion or things
):
    "One RSA figure per (SAE, threshold, dataset)."
    cfg    = SAE[sae]
    suffix = th_suffix(threshold) + ("_c" if centre else "")
    stim   = stimuli if dataset == "laion" else "max"     # things is stimulus-mode invariant (only the 100 test images)
    res    = {bb: np.load(EVALS / f"{dataset}_{bb}_{stim}{suffix}.npy", allow_pickle=True).item() for bb in BACKBONES}
    Path("figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), sharey="row" if kind == "main" else False)
    if kind == "main":
        for c, bb in enumerate(BACKBONES):
            p_st = corrected(res[bb], cfg["star"], cfg["meta"], "base")
            p_dg = corrected(res[bb], cfg["dagger"], cfg["meta"], "tefull") if cfg["dagger"] else {}
            for r, (group, rois) in enumerate(ROI_GROUPS.items()):
                rois = [x for x in rois if x in res[bb]["rois"]]
                subplot(axes[r][c], [res[bb]["rois"][x] for x in rois], rois, cfg["bars"], True, [p_st[x] for x in rois], [p_dg.get(x, 1) for x in rois], cfg["meta"])
                if r == 0: axes[r][c].set_title(BACKBONE_LABELS[bb])
                if c == 0: axes[r][c].set_ylabel(f"{group}\nRSA (Spearman ρ)")
    else:
        bars = [cfg["meta"]] + cfg["controls"]
        above = {bb: {c: corrected(res[bb], f"{c}_{cfg['meta']}", c, cfg["meta"]) for c in cfg["controls"]} for bb in BACKBONES}
        for ax, roi in zip(axes.flat, [x for rois in ROI_GROUPS.values() for x in rois]):
            bbs = [bb for bb in BACKBONES if roi in res[bb]["rois"]]
            subplot(ax, [res[bb]["rois"][roi] for bb in bbs], [BACKBONE_LABELS[bb] for bb in bbs], bars, False, [1] * len(bbs), [1] * len(bbs), cfg["meta"],
                    {c: [above[bb][c][roi] for bb in bbs] for c in cfg["controls"]})
            ax.set_title(roi)
        for ax in axes[:, 0]: ax.set_ylabel("RSA (Spearman ρ)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="0.6", hatch="////", lw=0)); labels.append("noise ceiling")
    if kind == "main": handles.append(plt.Line2D([], [], ls="", marker="$*$", color="black")); labels.append(f"{BAR_LABELS[cfg['meta']]} > base")
    if kind == "supp": handles.append(plt.Line2D([], [], ls="", marker="$*$", color="black")); labels.append("control > meta-learned")
    if kind == "main" and cfg["dagger"]: handles.append(plt.Line2D([], [], ls="", marker=r"$\dagger$", color=BAR_COLORS[cfg["meta"]])); labels.append("meta-learned > multitask")
    fig.legend(handles, labels, frameon=False, ncol=-(-len(labels) // 2) if len(labels) > 8 else len(labels), loc="upper center", bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    name = f"brain_rsa{'_supp' if kind == 'supp' else ''}_{sae}_{stimuli}{suffix}_{dataset}"
    for ext in ["png", "pdf", "svg"]: fig.savefig(f"figures/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}.{{png,pdf,svg}}")
