import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastcore.script import call_parse
from scipy.stats import spearmanr, wilcoxon

from metalign.data import Things, load_backbone, prepare_things_spose
from metalign.model import get_model
from metalign.utils import (
    calc_cka,
    calc_within_category_discriminability,
    fix_state_dict,
)

_ = torch.set_grad_enabled(False)

def load_setup(path):
    ckpt = torch.load(path, weights_only=False)
    m = get_model(ckpt['config']); m.load_state_dict(fix_state_dict(ckpt['state_dict'])); m.eval()
    return m

def rsa_within(reps, spose, coarse, min_members=6):
    """Spearman RSA between model and human similarity, within each coarse category.

    Args:
        reps (torch.Tensor): per-concept model representations (concept, feature).
        spose (torch.Tensor): human SPoSE embedding (concept, 66).
        coarse (torch.Tensor): binary category membership (concept, category).
        min_members: skip a category with fewer members.

    Returns:
        dict category-index -> Spearman rho between model cosine and human dot pairwise similarities.
    """
    reps_n = torch.nn.functional.normalize(reps, dim=1)
    model_sim = reps_n @ reps_n.T
    human_sim = spose @ spose.T
    out = {}
    for c in range(coarse.shape[1]):
        idx = torch.where(coarse[:, c] > 0)[0]
        if idx.numel() < min_members: continue
        iu = torch.triu_indices(idx.numel(), idx.numel(), offset=1)
        m = model_sim[idx][:, idx][iu[0], iu[1]]
        h = human_sim[idx][:, idx][iu[0], iu[1]]
        out[c] = spearmanr(m.numpy(), h.numpy()).statistic
    return out

def cka_within(reps, spose, coarse, min_members=6):
    """Linear CKA between model and human representations, within each coarse category.

    Args:
        reps (torch.Tensor): per-concept model representations (concept, feature).
        spose (torch.Tensor): human SPoSE embedding (concept, 66).
        coarse (torch.Tensor): binary category membership (concept, category).
        min_members: skip a category with fewer members.

    Returns:
        dict category-index -> CKA, the same statistic as the whole-set geometry analysis.
    """
    out = {}
    for c in range(coarse.shape[1]):
        idx = torch.where(coarse[:, c] > 0)[0]
        if idx.numel() < min_members: continue
        out[c] = calc_cka(reps[idx].unsqueeze(0), spose[idx].unsqueeze(0)).item()
    return out

@call_parse
def main(
    setups: str = "main", # comma-separated meta-learner setups to compare against base
    out_csv: str = None,              # default data/evals/f3_within_<setups>.csv
):
    "Within-category (identity-level) tests on THINGS for base vs each named setup."
    names = setups.split(",")
    out_csv = out_csv or f"data/evals/f3_within_{setups.replace(',', '-')}.csv"
    backbones = json.load(open("data/backbone_reps/backbones.json"))
    best = json.load(open("data/checkpoints/best_models.json"))

    imgs = [str(x).split("/")[-2] for x in Things().images]
    fine = torch.tensor([{l: i for i, l in enumerate(sorted(set(imgs)))}[l] for l in imgs])
    uids = [l.strip() for l in open("data/external/unique_id.txt")]
    md = torch.from_numpy(pd.read_table("data/external/THINGS_metadata.tsv").to_numpy())
    uid_to_cat = dict(zip(uids, md))
    coarse_img = torch.stack([uid_to_cat[c] for c in imgs]).float()

    rows = []
    for bb, stem in backbones.items():
        reps = torch.from_numpy(load_backbone(f"data/backbone_reps/things_{stem}.h5"))
        cat_reps, spose = prepare_things_spose(load_backbone(f"data/backbone_reps/things_{stem}.h5"))
        rsa_base = rsa_within(cat_reps, spose, md.float())
        cka_base = cka_within(cat_reps, spose, md.float())
        disc_base = calc_within_category_discriminability(reps, fine, coarse_img)

        for s in names:
            m = load_setup(best[f"[{s}]"][bb])
            enc = m.encode(cat_reps)
            disc_s = calc_within_category_discriminability(m.encode(reps), fine, coarse_img)
            for metric, fn, base_d in [("rsa_within", rsa_within, rsa_base), ("cka_within", cka_within, cka_base)]:
                d_s = fn(enc, spose, md.float())
                cats = sorted(set(base_d) & set(d_s))
                b = np.array([base_d[c] for c in cats]); v = np.array([d_s[c] for c in cats])
                rows.append({"backbone": bb, "setup": s, "metric": metric, "n_cat": len(cats),
                             "base": b.mean(), "value": v.mean(), "diff": (v - b).mean(), "p_wilcoxon": wilcoxon(v, b).pvalue})
                print(f"{bb} [{s}]: {metric} base {b.mean():.3f} -> {v.mean():.3f} (Δ{(v-b).mean():+.3f}, p={wilcoxon(v,b).pvalue:.3g})")
            rows.append({"backbone": bb, "setup": s, "metric": "discriminability", "n_cat": np.nan,
                         "base": disc_base, "value": disc_s, "diff": disc_s - disc_base, "p_wilcoxon": np.nan})
            print(f"{bb} [{s}]: disc base {disc_base:.3f} -> {disc_s:.3f} (Δ{disc_s-disc_base:+.3f})")

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"saved {out_csv}")
