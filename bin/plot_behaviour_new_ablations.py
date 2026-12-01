"""Supplementary behaviour figures: reference controls, matched task counts, DINOv3 SAE tasks, Muon, and one head per task.

For each setup family, plot absolute McFadden/odd-one-out R^2 for the backbone (base), the alternative
setups, and the main meta-learner, across the six behaviour evaluations.

R^2 comes from the trial files, weighted per trial, as in bin/plot_evals.py (Fig. 2) and bin/plot_ablations.py.
The group BMC sums NLL per participant, so it is trial-weighted too; the r2_* columns of the stats CSVs average
participants instead and disagree with their own PXP where trial counts are unbalanced. A figure falls back to
those columns only when a setup has no trial file, and then the whole figure does, so one panel never mixes the
two. Every figure states which weighting it used.
"""
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastcore.script import call_parse
from groupBMC import GroupBMC

BACKBONES = ["siglip2", "mae", "dinov3", "clip"]
BACKBONE_LABELS = {"siglip2": "SigLIP2", "mae": "MAE", "dinov3": "DINOv3", "clip": "CLIP"}

# (dataset, subset, panel title); category/reward come from the learning CSVs and carry no subset.
PANELS = [("things", "all", "THINGS"),
          ("levels", "within_class", "Levels Within-Class"),
          ("levels", "between_class", "Levels Between-Class"),
          ("levels", "class_border", "Levels Class-Border"),
          ("category", "", "Category Learning"),
          ("reward", "", "Reward Learning")]

# name -> ordered alternative setups. tasks setups are the mean over their three draws.
FIGURES = {"muon":    ["muon"],
           "dinosae": ["dinosae"],
           "controls": ["probe", "nearestconcept", "pca", "whiten", "randproj"],
           "multitask_heads": ["static_linear"],
           # one matched count: 499 is the count of the mid-level tasks and below the count of the entangled tasks (768), so it does not favour the disentangled tasks
           "taskmatch": ["raw", "midsae", "tasks499"]}
NO_BASE = {"taskmatch"}  # the matched-count comparison is between task distributions, not against base
NO_MAIN = {"dinosae", "taskmatch"}  # dinosae: compared against base only; taskmatch: the full model has an unmatched task count
VS_MAIN = {"controls"}   # the asterisk marks a control that is a better model than meta-learned, not than base
BMC3 = {"multitask_heads"}  # one three-model group BMC, so the star marks the best of the three models
PXP_WIN = 0.95

EVAL_DIR = {"things": "data/evals/thingso1o",      "levels": "data/evals/levelso1o",
            "category": "data/evals/categorylearning", "reward": "data/evals/rewardlearning"}
NULL_NLL = {"things": np.log(3), "levels": np.log(3), "category": np.log(2), "reward": np.log(2)}

LABELS = {"base": "base", "main": "meta-learned", "tasks499": "high-level disentangled, 499 tasks", "muon": "meta-learned (Muon)",
          "dinosae": "meta-learned (DINOv3 SAE tasks)", "static_linear": "multitask (one head per task)",
          "midsae": "mid-level disentangled, 499 tasks", "raw": "high-level entangled, 768 tasks",
          "probe": "linear probe", "nearestconcept": "nearest concept", "pca": "PCA", "whiten": "whitening", "randproj": "random projection"}
MAIN_LABEL = {}  # figure name -> legend label of the main meta-learner, where it differs from LABELS
# colours as in the main figures: base red, meta-learned purple, multitask magenta, entangled orange, mid-level yellow; the other
# setups take the rest of the matplotlibrc cycle
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
COLORS = {"base": C[0], "main": C[1], "static_linear": C[7], "raw": C[2], "midsae": C[3], "tasks499": "#C4B9E0", "dinosae": C[6], "muon": C[5],
          "probe": C[2], "nearestconcept": C[3], "pca": C[4], "whiten": C[5], "randproj": C[6]}
COLOR_IN = {("taskmatch", "tasks499"): C[1]}  # the only high-level disentangled bar of that figure takes the colour of the main text

def load_stats():
    "Every behaviour CSV in one frame, keyed uniformly by (dataset, subset, experiment, backbone, comparison)."
    o1o = pd.read_csv("data/evals/o1o_stats.csv")
    cat = pd.read_csv("data/evals/categorylearning/stats.csv").assign(dataset="category", subset="")
    rew = pd.read_csv("data/evals/rewardlearning/stats.csv").assign(dataset="reward", subset="")
    return pd.concat([o1o, cat, rew], ignore_index=True)

def cell(df, dataset, subset, backbone, experiments, col):
    "Mean of `col` over the given experiments in one (dataset, subset, backbone) cell; NaN if absent."
    m = df[(df.dataset == dataset) & (df.subset == subset) & (df.backbone == backbone)
           & (df.comparison == "meta_vs_base") & df.experiment.isin(experiments)]
    return m[col].mean() if len(m) else np.nan

def multitask_cell(bmc, dataset, subset, backbone):
    """Bar heights and best-model flags for one base/multitask/meta cell, all from one three-model BMC.

    Args:
        bmc (pd.DataFrame): rows written by bin/compare_multitask.py, one per evaluation cell.
        dataset (str), subset (str), backbone (str): the evaluation cell.

    Returns:
        tuple: (heights, flags), each of length 3, ordered base, multitask, meta; a flag is True if the PXP of that model exceeds PXP_WIN.
    """
    r = bmc[(bmc.dataset == dataset) & (bmc.subset == subset) & (bmc.backbone == backbone)].iloc[0]
    models = ["base", "multitask", "meta"]
    return [r[f"r2_{m}"] for m in models], [r[f"pxp_{m}"] > PXP_WIN for m in models]

def expand(alt):
    "tasks families average their three draws; every other setup is itself."
    return [f"{alt}_draw{d}" for d in range(3)] if alt.startswith("tasks") else [alt]

def source(series):
    "The (experiment, NLL column) a series reads; base and main both live in the `main` trial file."
    if series == "base": return "main", "base_nll"
    if series == "main": return "main", "meta_nll"
    return series, "meta_nll"

def trial_files(series):
    "Every trial file a figure with these series needs."
    return [Path(f"{EVAL_DIR[ds]}/{e}_{bb}_trials.h5")
            for ds, _, _ in PANELS for bb in BACKBONES for s in series for e in expand(source(s)[0])]

@lru_cache(maxsize=None)
def trials(dataset, experiment, backbone):
    "One trial file, cached so a figure reads each at most once."
    return pd.read_hdf(f"{EVAL_DIR[dataset]}/{experiment}_{backbone}_trials.h5", "trials")

def rows(dataset, subset, experiment, backbone):
    "The trials of one evaluation cell; '' and 'all' mean the pooled set."
    df = trials(dataset, experiment, backbone)
    return df if subset in ("", "all") else df[df.triplet_type == subset]

def trial_r2(dataset, subset, backbone, series):
    "Trial-weighted McFadden R2 of one series in one cell, averaged over task draws."
    exp, col = source(series)
    return float(np.mean([1 - rows(dataset, subset, e, backbone)[col].mean() / NULL_NLL[dataset]
                          for e in expand(exp)]))

def trial_pxp(dataset, subset, backbone, series, vs_main=False):
    "PXP that this setup beats base (or the main meta-learner if `vs_main`), from the same trial file as its bar; task draws are averaged."
    exp, _ = source(series)
    out = []
    for e in expand(exp):
        nll = rows(dataset, subset, e, backbone).groupby("participant_id")[["base_nll", "meta_nll"]].sum()
        if vs_main: nll["base_nll"] = rows(dataset, subset, "main", backbone).groupby("participant_id").meta_nll.sum()  # aligned on participant
        out.append(GroupBMC(-nll.values.T).get_result().protected_exceedance_probability[1])
    return float(np.mean(out))

def make_figure(df, bmc, name, alts):
    "One figure: six behaviour panels, grouped bars base + alternatives + main per backbone."
    series = ([] if name in NO_BASE else ["base"]) + alts + ([] if name in NO_MAIN else ["main"])
    trial_weighted = name in BMC3 or all(f.exists() for f in trial_files(series))
    w = 0.8 / len(series)
    off = lambda si: (si - (len(series) - 1) / 2) * w
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for ax, (dataset, subset, ptitle) in zip(axes.flat, PANELS):
        x = np.arange(len(BACKBONES))
        H = np.full((len(series), len(BACKBONES)), np.nan)
        best = {}
        if name in BMC3:
            for bi, bb in enumerate(BACKBONES):
                H[:, bi], best[bi] = multitask_cell(bmc, dataset, subset, bb)
        for si, s in enumerate(series):
            stars = []
            for bi, bb in enumerate(BACKBONES):
                testable = s not in ("base", "main") and name not in BMC3 and name not in NO_BASE
                if name in BMC3:     star = best[bi][si]                       # heights set by multitask_cell
                elif trial_weighted:
                    H[si, bi] = trial_r2(dataset, subset, bb, s)
                    star = testable and trial_pxp(dataset, subset, bb, s, name in VS_MAIN) > PXP_WIN
                else:
                    star = testable and cell(df, dataset, subset, bb, expand(s), "pxp_meta") > PXP_WIN
                    if   s == "base": H[si, bi] = cell(df, dataset, subset, bb, ["main"], "r2_base")
                    elif s == "main": H[si, bi] = cell(df, dataset, subset, bb, ["main"], "r2_meta")
                    else:             H[si, bi] = cell(df, dataset, subset, bb, expand(s), "r2_meta")
                stars.append(star)
            ax.bar(x + off(si), H[si], w, color=COLOR_IN.get((name, s), COLORS[s]), alpha=0.8, edgecolor="black", linewidth=1, label=MAIN_LABEL.get(name, LABELS[s]) if s == "main" else LABELS[s])
            for xi, (h, st) in enumerate(zip(H[si], stars)):
                if st and not np.isnan(h):
                    ax.text(x[xi] + off(si), h + (0.006 if h >= 0 else -0.006), "*", ha="center",
                            va="bottom" if h >= 0 else "top", fontsize=11, fontweight="bold")
        ax.axhline(0, color="grey", linewidth=0.6)
        ax.set_title(ptitle); ax.set_ylabel(r"McFadden's $R^2$")
        ax.set_xticks(x); ax.set_xticklabels([BACKBONE_LABELS[b] for b in BACKBONES])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    two_rows = len(series) > 4                                                 # long legends take two rows above the panels
    fig.legend(handles, labels, loc="upper center", ncol=-(-len(series) // 2) if two_rows else len(series), frameon=False)
    missing = sorted({f.name.rsplit("_", 2)[0] for f in trial_files(series) if not f.exists()})
    if not trial_weighted: fig.text(0.5, -0.01, r"$R^2$ weighted per participant (stats CSV), which is NOT the Fig. 2 convention; no trial file for: "
                                    + ", ".join(missing), ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.92 if two_rows else 0.96])
    Path("figures").mkdir(exist_ok=True)
    for ext in ["png", "pdf", "svg"]: fig.savefig(f"figures/behaviour_ablations_{name}.{ext}", bbox_inches="tight")
    plt.close(fig)

@call_parse
def main():
    "Write figures/behaviour_ablations_<name>.{png,pdf,svg} for every setup family."
    df = load_stats()
    for name, alts in FIGURES.items():
        bmc = pd.read_csv(f"data/evals/multitask_stats_{alts[0]}.csv").fillna({"subset": ""}) if name in BMC3 else None
        make_figure(df, bmc, name, alts)
        print(f"wrote figures/behaviour_ablations_{name}.{{png,pdf,svg}}")
