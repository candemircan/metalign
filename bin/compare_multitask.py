"""Base, multitask and meta in one group Bayesian model comparison per evaluation cell.

bin/compare_o1o.py and bin/compare_learning.py write two-model comparisons per experiment, so base vs meta
comes from the separate `main` run. The multitask trial files carry all three NLLs, so here the whole model set
is scored on one fit, and the PXPs of the three models are mutually consistent. The multitask model is the
task-embedding readout (tefull), as in the brain figures; the model with one head per task (static_linear)
is written too, for the supplementary figure.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from groupBMC import GroupBMC

# dataset label -> (eval directory, chance NLL, subset label of the pooled row)
DATASETS = {"things":   ("data/evals/thingso1o",        np.log(3), "all"),
            "levels":   ("data/evals/levelso1o",        np.log(3), "all"),
            "category": ("data/evals/categorylearning", np.log(2), ""),
            "reward":   ("data/evals/rewardlearning",   np.log(2), "")}
BACKBONES = ["siglip2", "mae", "dinov3", "clip"]
MODELS = ["base_nll", "multitask_nll", "meta_nll"]

def compare_cell(df, null_nll, keys):
    """One row for a (dataset, subset, backbone) cell: McFadden R2, frequency and PXP of all three models.

    Args:
        df (pd.DataFrame): trials with participant_id and the three NLL columns.
        null_nll (float): chance NLL of the task, for McFadden's R2.
        keys (dict): identifying columns copied into the row.

    Returns:
        dict: keys plus r2_/freq_/pxp_ per model.
    """
    p_sum = df.groupby("participant_id")[MODELS].sum()
    # R2 is trial-weighted, as in bin/plot_evals.py (Fig. 2). The BMC sums NLL per participant, so it is
    # trial-weighted too; averaging participants instead inverts the bar against the PXP where trial counts
    # are unbalanced (Levels subsets run from 1 to 158 trials per participant).
    r2  = 1 - df[MODELS].mean() / null_nll
    res = GroupBMC(-p_sum.values.T).get_result()
    row = {**keys, "n_participants": len(p_sum)}
    for i, col in enumerate(MODELS):
        m = col.replace("_nll", "")
        row[f"r2_{m}"], row[f"freq_{m}"] = r2[col], res.frequency_mean[i]
        row[f"pxp_{m}"] = res.protected_exceedance_probability[i]
    return row

if __name__ == "__main__":
    for setup in ["tefull", "static_linear"]:
        rows = []
        for dataset, (eval_path, null_nll, top) in DATASETS.items():
            for backbone in BACKBONES:
                h5 = Path(eval_path) / f"{setup}_{backbone}_trials.h5"
                # `meta_nll` in the file is the multitask model and `main_nll` the meta-learner; rename so the
                # BMC output columns read as the figure labels do.
                df = pd.read_hdf(h5, key="trials").rename(columns={"meta_nll": "multitask_nll", "main_nll": "meta_nll"})
                rows.append(compare_cell(df, null_nll, {"dataset": dataset, "subset": top, "backbone": backbone}))
                for tt in sorted(df["triplet_type"].unique()) if "triplet_type" in df else []:
                    rows.append(compare_cell(df[df.triplet_type == tt], null_nll,
                                             {"dataset": dataset, "subset": tt, "backbone": backbone}))

        out = Path(f"data/evals/multitask_stats_{setup}.csv")
        stats_df = pd.DataFrame(rows)
        stats_df.to_csv(out, index=False)
        print(f"Saved {out}")
        cols = ["dataset", "subset", "backbone", "r2_base", "r2_multitask", "r2_meta", "pxp_base", "pxp_multitask", "pxp_meta"]
        print(stats_df[cols].to_string(index=False))
