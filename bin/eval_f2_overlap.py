import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from fastcore.script import call_parse
from scipy.stats import linregress, pearsonr, spearmanr

from metalign.data import load_backbone, prepare_things_spose
from metalign.model import get_model
from metalign.utils import fix_state_dict

_ = torch.set_grad_enabled(False)
N_LATENTS = 49152

def load_setup(path):
    ckpt = torch.load(path, weights_only=False)
    m = get_model(ckpt['config']); m.load_state_dict(fix_state_dict(ckpt['state_dict'])); m.eval()
    return m

def iter_top(path):
    "Yield (indices, activations) of the top-k active latents per image, from a .npy object array or an h5 of per-image groups."
    if path.endswith(".npy"):
        for d in np.load(path, allow_pickle=True): yield d["indices"], d["activations"]
    else:
        with h5py.File(path, "r") as f:
            for k in range(len(f)): yield f[str(k)]["indices"][:], f[str(k)]["activations"][:]

def kept_latents(coco_sae):
    "Boolean mask of training-task latents: nonzero in >=120 coco_train images."
    counts = np.zeros(N_LATENTS, dtype=np.int64)
    for idx, _ in iter_top(coco_sae): counts[idx] += 1
    return counts >= 120

def concept_overlap(uids, things_sae, kept):
    "Per-concept count of top-k latents that are training tasks, averaged over the concept's images."
    parents = [p.parent.name for p in sorted(Path("data/external/THINGS").glob("*/*.jpg"))]
    per_img = np.array([kept[idx].sum() for idx, _ in iter_top(things_sae)])
    by = {}
    for k, c in enumerate(parents): by.setdefault(c, []).append(per_img[k])
    return np.array([np.mean(by[u]) for u in uids])

def sae_concept_reps(uids, things_sae, kept):
    """Per-concept representation in the training vocabulary: mean top-k activation over kept latents.

    Args:
        uids: concept unique_ids in canonical order.
        things_sae: THINGS task-SAE activations.
        kept (np.ndarray): boolean mask of training-task latents (N_LATENTS,).

    Returns:
        np.ndarray per-concept kept-latent representation (concept, n_kept).
    """
    pos = -np.ones(N_LATENTS, dtype=np.int64); pos[kept] = np.arange(kept.sum())
    uid_pos = {u: i for i, u in enumerate(uids)}
    parents = [p.parent.name for p in sorted(Path("data/external/THINGS").glob("*/*.jpg"))]
    S = np.zeros((len(uids), int(kept.sum())), dtype=np.float32); n = np.zeros(len(uids))
    for k, (idx, act) in enumerate(iter_top(things_sae)):
        c = uid_pos[parents[k]]; m = kept[idx]
        S[c, pos[idx[m]]] += act[m]; n[c] += 1
    return S / n[:, None]

def per_concept_rsa(reps, spose):
    """Per-concept Spearman RSA of model cosine similarity to human (SPoSE dot) similarity, self excluded.

    Args:
        reps (torch.Tensor): concept representations (concept, feature).
        spose (torch.Tensor): human embedding (concept, 66).

    Returns:
        np.ndarray per-concept RSA (concept,).
    """
    xn = torch.nn.functional.normalize(reps, dim=1)
    ms = (xn @ xn.T).numpy(); hs = (spose @ spose.T).numpy()
    n = ms.shape[0]; out = np.empty(n)
    for i in range(n):
        o = np.arange(n) != i
        out[i] = spearmanr(ms[i, o], hs[i, o]).statistic
    return out

def regress(overlap, gain):
    "Pearson/Spearman/OLS of gain on overlap and the low/high decile means, over finite pairs."
    ok = np.isfinite(overlap) & np.isfinite(gain); o, g = overlap[ok], gain[ok]
    pear = pearsonr(o, g); lin = linregress(o, g)
    dec = np.digitize(o, np.quantile(o, np.linspace(0, 1, 11)[1:-1]))
    return {"r": pear.statistic, "p": pear.pvalue, "spearman": spearmanr(o, g).statistic, "slope": lin.slope,
            "r2": pear.statistic**2, "lo": g[dec == 0].mean(), "hi": g[dec == 9].mean(), "n": int(ok.sum())}

@call_parse
def main(
    setup: str = "main",                                                                  # meta-learner setup: main (CLIP SAE) or dinosae (DINO SAE)
    things_sae: str = "data/sae/things_sae-top_k-64-cls_only-layer_11-hook_resid_post.h5", # THINGS task-SAE activations
    coco_sae: str = "data/sae/coco_train_sae-top_k-64-cls_only-layer_11-hook_resid_post.npy", # coco_train task-SAE activations (kept filter)
):
    "Do count- and SPoSE-alignment overlap of the train vocabulary predict the per-concept human-alignment gain?"
    backbones = json.load(open("data/backbone_reps/backbones.json"))
    best = json.load(open("data/checkpoints/best_models.json"))
    uids = [l.strip() for l in open("data/external/unique_id.txt")]
    spose = torch.from_numpy(np.loadtxt("data/external/spose_embedding_66d_sorted.txt").astype(np.float32))

    kept = kept_latents(coco_sae)
    overlap = concept_overlap(uids, things_sae, kept)                       # coverage count
    overlap_sem = per_concept_rsa(torch.from_numpy(sae_concept_reps(uids, things_sae, kept)), spose)  # SPoSE-aligned

    figobj, axes = plt.subplots(1, len(backbones), figsize=(4 * len(backbones), 4))
    rows = []; gains = {}
    for ax, (bb, stem) in zip(axes, backbones.items()):
        cat_reps, _ = prepare_things_spose(load_backbone(f"data/backbone_reps/things_{stem}.h5"))
        base_rsa = per_concept_rsa(cat_reps, spose)
        meta_rsa = per_concept_rsa(load_setup(best[f"[{setup}]"][bb]).encode(cat_reps), spose)
        gain = meta_rsa - base_rsa; gains[bb] = gain

        cnt, sem = regress(overlap, gain), regress(overlap_sem, gain)
        rows.append({"setup": setup, "backbone": bb, "gain_mean": gain.mean(),
                     "count_r": cnt["r"], "count_r2": cnt["r2"], "count_lo": cnt["lo"], "count_hi": cnt["hi"],
                     "sem_r": sem["r"], "sem_p": sem["p"], "sem_r2": sem["r2"], "sem_slope": sem["slope"],
                     "sem_lo": sem["lo"], "sem_hi": sem["hi"], "sem_n": sem["n"]})
        print(f"[{setup}] {bb}: gain {gain.mean():+.3f} | count r={cnt['r']:+.3f} R2={cnt['r2']:.3f} | "
              f"SPoSE-align r={sem['r']:+.3f} (p={sem['p']:.2g}) R2={sem['r2']:.3f} decile lo {sem['lo']:+.3f} hi {sem['hi']:+.3f}")
        ax.scatter(overlap_sem, gain, s=4, alpha=.3)
        xs = np.array([np.nanmin(overlap_sem), np.nanmax(overlap_sem)])
        lin = linregress(overlap_sem[np.isfinite(overlap_sem)], gain[np.isfinite(overlap_sem)])
        ax.plot(xs, lin.intercept + lin.slope * xs, "r"); ax.axhline(0, color="k", lw=.5)
        ax.set_title(f"{bb}  r={sem['r']:.2f}"); ax.set_xlabel("SPoSE-aligned overlap"); ax.set_ylabel("RSA gain (meta-base)")

    Path(f"data/evals/f2_overlap_{setup}.csv").write_text(pd.DataFrame(rows).to_csv(index=False))
    np.savez(f"data/evals/f2_overlap_{setup}.npz", overlap=overlap, overlap_sem=overlap_sem, **gains)
    fig = f"figures/f2_overlap_sem_{setup}.svg"
    Path(fig).parent.mkdir(parents=True, exist_ok=True); figobj.tight_layout(); figobj.savefig(fig)
    print(f"saved data/evals/f2_overlap_{setup}.csv, .npz and {fig}")
