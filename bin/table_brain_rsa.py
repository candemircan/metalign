"""Table of the RSA permutation tests: per backbone x ROI x comparison, the mean rho difference, the number of subjects
where the first setup is higher, the Fisher-combined one-sided p and its BH correction across ROIs within each
(backbone, comparison) family, as in bin/plot_brain_rsa.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from eval_brain_rsa import EXTRA, ROIS, th_suffix
from fastcore.script import call_parse

from metalign.utils import fdr_bh, fisher_pval

EVALS = Path("data/evals/brain_rsa")
BACKBONES = ["siglip2", "mae", "dinov3", "clip"]

@call_parse
def main(
    dataset: str = "laion",     # laion or things
    stimuli: str = "max",       # laion stimulus set (max/shared)
    threshold: float = 0.1429,  # ncsnr threshold; th2 primary
    centre: bool = True,        # read the centred-rep runs
):
    "Write the permutation-test table for every comparison stored in the RSA results."
    suffix = th_suffix(threshold) + ("_c" if centre else "")
    pairs  = {"main_base": ("main", "base"), "main_tefull": ("main", "tefull"), "dinosae_base": ("dinosae", "base"), **{n: (a, b) for n, a, b in EXTRA}}
    rows = []
    for bb in BACKBONES:
        res  = np.load(EVALS / f"{dataset}_{bb}_{stimuli}{suffix}.npy", allow_pickle=True).item()
        rois = [r for r in ROIS if r in res["rois"]]
        for n in res["rois"][rois[0]]["p_subj"]:
            a, b = pairs[n]
            p    = {r: fisher_pval(res["rois"][r]["p_subj"][n]) for r in rois}
            q    = fdr_bh(p)
            for r in rois:
                d = res["rois"][r]["rho"][a] - res["rois"][r]["rho"][b]
                rows.append(dict(backbone=bb, comparison=n, roi=r, d_rho=d.mean(), n_higher=int((d > 0).sum()), n_subj=len(d), p=p[r], p_bh=q[r]))
    df  = pd.DataFrame(rows)
    out = EVALS / f"{dataset}_tests_{stimuli}{suffix}.csv"
    df.to_csv(out, index=False)
    print(df.round(4).to_string())
    print(f"saved {out}")
