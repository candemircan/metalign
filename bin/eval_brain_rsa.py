"""RSA on repeated-stimulus fMRI: 1-Pearson correlation-distance RDMs compared with Spearman rho.

Brain RDM: 1 - Pearson correlation between condition-averaged voxel patterns, per ROI per subject. Model RDM:
1 - Pearson correlation between condition base/tefull/main reps. Comparison, noise ceiling, per-subject
permutation significance and stimulus-bootstrap CIs all use Spearman rho (Nili et al. 2014). THINGS and LAION
kept separate.
"""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from fastcore.script import call_parse
from huggingface_hub import hf_hub_download
from scipy.stats import rankdata

from metalign.data import Things, load_backbone
from metalign.utils import encode

NCSNR = {"th1": 0.1005, "th2": 0.1429, "th5": 0.2294}  # ncsnr thresholds = single-trial NC 1/2/5% (Allen et al. 2022); th2 primary
FLOOR = 30                                             # drop an ROI-subject with fewer pooled selected voxels

def nc_to_ncsnr(nc, n):
    """Noise-ceiling SNR from a percent noise ceiling (Allen et al. 2022, NSD; NC = 100 ncsnr^2 / (ncsnr^2 + 1/n)).

    Args:
        nc (np.ndarray): noise ceiling in percent (0-100), averaged over n trials.
        n (int): trials averaged into nc (1 single-trial; 12 for the LAION 12-rep map).

    Returns:
        np.ndarray: ncsnr = sqrt((nc/100) / (1 - nc/100) / n).
    """
    f = np.asarray(nc, dtype=float) / 100
    return np.sqrt(f / (1 - f) / n)

def th_suffix(th):
    "Output-name suffix for an ncsnr threshold; th2 (primary) is canonical (no suffix)."
    tok = next((k for k, v in NCSNR.items() if abs(v - th) < 1e-6), f"th{th:g}")
    return "" if tok == "th2" else f"_{tok}"

def load_roi_responses(par_no, threshold, rois):
    """Read only the selected-ROI voxel rows of one participant's ResponseData.

    Args:
        par_no (int): participant number.
        threshold (float): minimum ncsnr for a voxel (single-trial NC inverted at n=1).
        rois (list[str]): ROI names; hemisphere columns (l/r prefixed) are pooled when present.

    Returns:
        tuple: (Y, NC, roi_masks) with Y (trials, voxels), NC (voxels,) in [0, 1] (single-trial),
            roi_masks {roi: bool mask over the voxel axis}.
    """
    p_brain = Path("data/external/brain_data")
    vox = pd.read_csv(p_brain / f"sub-0{par_no}_VoxelMetadata.csv")
    good = vox[nc_to_ncsnr(vox.nc_singletrial, 1) > threshold]

    roi_ids = {}
    for roi in rois:
        cols = [c for c in (roi, f"l{roi}", f"r{roi}") if c in good.columns]
        roi_ids[roi] = set(good[good[cols].any(axis=1)].voxel_id)

    sel_ids = np.array(sorted(set().union(*roi_ids.values())))
    with h5py.File(p_brain / f"sub-0{par_no}_ResponseData.h5", "r") as f:
        Y = f["ResponseData/block0_values"][sel_ids, :].T  # (trials, voxels)

    nc_by_id = dict(zip(good.voxel_id, good.nc_singletrial / 100))
    NC = np.array([nc_by_id[v] for v in sel_ids])
    roi_masks = {roi: np.isin(sel_ids, list(ids)) for roi, ids in roi_ids.items()}
    return Y, NC, roi_masks

ROIS   = ["V1", "V2", "V3", "hV4", "EBA", "FFA", "OFA", "STS", "PPA", "RSC", "TOS", "LOC"]  # l+r pooled
# every bar computed in one pass; the plot picks a subset per figure. base backbone; main/dinosae meta (CLIP/DINO
# task SAE); tefull task-embedding multitask; probe/pca/whiten/nearestconcept/saedirect controls.
ALL_SETUPS = "base,tefull,main,dinosae,probe,pca,whiten,nearestconcept,saedirect"
THINGS_SUBJECTS = (1, 2, 3)
LAION_SUBJECTS  = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
LAION_ROI_MATCH = {
    "V1": ("V1v", "V1d"), "V2": ("V2v", "V2d"), "V3": ("V3v", "V3d"), "hV4": ("hV4",),
    "EBA": ("EBA",), "FFA": ("FFA",), "OFA": ("OFA",), "STS": ("pSTSfaces",),
    "PPA": ("PPA",), "RSC": ("MPA",), "TOS": ("OPA",), "LOC": ("lobjects", "vobjects"),
}
NC_DESC_DEFAULT = {"max": "Noiseceiling12rep", "shared": "NoiseceilingAllrep", "all": "NoiseceilingAllrep"}

def avg_by_condition(betas, conditions, n):
    """Condition-mean patterns.

    Args:
        betas (np.ndarray): single-trial patterns (trial, feature).
        conditions (np.ndarray): condition id per trial (integers 0..n-1).
        n (int): number of conditions.

    Returns:
        np.ndarray: mean pattern per condition (condition, feature).
    """
    oh = (conditions[None, :] == np.arange(n)[:, None]).astype(betas.dtype)  # (condition, trial) one-hot
    return (oh @ betas) / oh.sum(1, keepdims=True)

def corr_rdm(patterns):
    """1 - Pearson correlation-distance RDM.

    Args:
        patterns (np.ndarray): condition patterns (condition, feature).

    Returns:
        np.ndarray: RDM (condition, condition).
    """
    return 1 - np.corrcoef(patterns)

def model_rdm(X, centre):
    """1 - Pearson correlation-distance RDM of model reps, optionally centred on the mean image first.

    Args:
        X (np.ndarray): model reps (condition, feature).
        centre (bool): subtract each feature's mean over the conditions before the RDM.

    Returns:
        np.ndarray: RDM (condition, condition).
    """
    # Pearson removes each image's own mean, not the mean image: an offset shared by all images compresses the RDM
    return corr_rdm(X - X.mean(0) if centre else X)

def _utri(M): return M[np.triu_indices(M.shape[0], 1)]
def spearman(a, b): return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])

def noise_ceiling(brains):
    """Spearman noise ceiling across subjects (Nili et al. 2014).

    Args:
        brains (list[np.ndarray]): per-subject RDMs (condition, condition) over the same conditions.

    Returns:
        tuple: (lower, upper) mean Spearman of each subject to the leave-one-out mean (lower) and to the group mean (upper).
    """
    vecs  = np.stack([_utri(b) for b in brains])
    group = vecs.mean(0)
    upper = np.mean([spearman(v, group) for v in vecs])
    lower = np.mean([spearman(v, (vecs.sum(0) - v) / (len(vecs) - 1)) for v in vecs])
    return lower, upper

def boot_ci(brains, models, n_boot, seed):
    """Percentile CI of the subject-mean Spearman rho under stimulus (condition) resampling.

    Args:
        brains (list[np.ndarray]): per-subject brain RDMs (condition, condition).
        models (list[np.ndarray]): one model RDM (shared stimulus set), reused across subjects.
        n_boot (int): resamples.
        seed (int): rng seed.

    Returns:
        np.ndarray: (2.5, 97.5) percentiles of the bootstrapped mean Spearman rho.
    """
    rng = np.random.default_rng(seed)
    mm  = models[0]; n = mm.shape[0]; out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n); sub = np.ix_(idx, idx)
        mv  = _utri(mm[sub])
        out[i] = np.mean([spearman(_utri(b[sub]), mv) for b in brains])
    return np.percentile(out, [2.5, 97.5])

def perm_diff_p(brain, Ma, Mb, n_perm, seed):
    """One-sided permutation-null p that spearman(brain,Ma) exceeds spearman(brain,Mb), permuting the brain condition labels.

    Args:
        brain (np.ndarray): brain RDM (condition, condition).
        Ma (np.ndarray): first model RDM.
        Mb (np.ndarray): second model RDM.
        n_perm (int): permutations.
        seed (int): rng seed.

    Returns:
        float: one-sided p that Ma aligns with the brain better than Mb, above the label-permuted null.
    """
    n, iu = brain.shape[0], np.triu_indices(brain.shape[0], 1)
    d_obs = spearman(_utri(brain), _utri(Ma)) - spearman(_utri(brain), _utri(Mb))
    # relabeling conditions moves the RDM cells but keeps their values, so rank the brain once and gather the ranks
    R = np.zeros_like(brain); R[iu] = rankdata(_utri(brain)); R = R + R.T
    z = lambda r: (r - r.mean()) / r.std()
    d = z(rankdata(_utri(Ma))) - z(rankdata(_utri(Mb)))              # both correlations share the permuted ranks' scale
    c = 1 / (len(d) * _utri(R).std())
    rng, cnt = np.random.default_rng(seed), 0
    for _ in range(n_perm):
        pi = rng.permutation(n)
        if (R[pi[iu[0]], pi[iu[1]]] @ d) * c >= d_obs: cnt += 1
    return (cnt + 1) / (n_perm + 1)

def comparisons(setups):
    """Permutation-significance pairs available in `setups`: each meta vs base and vs its multitask.

    Args:
        setups (list[str]): setup tags present in this run.

    Returns:
        list[tuple]: (name, meta_tag, ref_tag) for each testable pair.
    """
    want = [("main_base", "main", "base"), ("main_tefull", "main", "tefull"), ("dinosae_base", "dinosae", "base")]
    return [(n, a, b) for n, a, b in want if a in setups and b in setups]

# meta vs each reference control and the task-distribution contrasts: high-level vs entangled and mid-level, and each
# matched-count draw vs its counterpart
EXTRA = ([(f"main_{c}", "main", c) for c in ["pca", "whiten", "randproj", "probe", "nearestconcept", "saedirect"]] +
         [(f"dinosae_{c}", "dinosae", c) for c in ["pca", "whiten", "randproj"]] +
         [("main_raw", "main", "raw"), ("main_midsae", "main", "midsae")] +
         [(f"tasks768_draw{k}_raw", f"tasks768_draw{k}", "raw") for k in range(3)] +
         [(f"tasks499_draw{k}_midsae", f"tasks499_draw{k}", "midsae") for k in range(3)] +
         # multitask vs base in both directions: the test is one-sided and the sign differs between encoders
         [("tefull_base", "tefull", "base"), ("base_tefull", "base", "tefull")] +
         # each control vs meta, the other direction of the first six pairs, to mark the controls that are above meta
         [(f"{c}_main", c, "main") for c in ["pca", "whiten", "randproj", "probe", "nearestconcept", "saedirect"]] +
         # Muon vs base, and Muon vs AdamW in both directions; last, so the seeds of the pairs above do not depend on them
         [("muon_base", "muon", "base"), ("muon_main", "muon", "main"), ("main_muon", "main", "muon")])

def extra_comparisons(setups):
    """Extra permutation pairs available in `setups`, each with a fixed seed index that does not depend on which are present.

    Args:
        setups (list[str]): setup tags present in this run.

    Returns:
        list[tuple]: (seed index, name, meta_tag, ref_tag); indices start after the three `comparisons` pairs.
    """
    return [(3 + i, n, a, b) for i, (n, a, b) in enumerate(EXTRA) if a in setups and b in setups]

def perm_ps(brains, m_rdm, comps, ri, n_perm):
    """Per-subject permutation p for each indexed comparison, seeded as in `roi_stats`.

    Args:
        brains (list[np.ndarray]): per-subject brain RDMs (condition, condition) for this ROI.
        m_rdm (dict): setup tag -> model RDM (condition, condition).
        comps (list[tuple]): (seed index, name, meta, ref).
        ri (int): ROI index.
        n_perm (int): label permutations.

    Returns:
        dict: name -> per-subject p (subject,).
    """
    return {n: np.array([perm_diff_p(B, m_rdm[a], m_rdm[b], n_perm, (7000 + ci * 1000) * (ri + 1) + k2) for k2, B in enumerate(brains)])
            for ci, n, a, b in comps}

def roi_stats(brains, m_rdm, setups, comps, ri, n_boot, n_perm):
    """RSA statistics for one ROI: per-subject rho, bootstrap CI, noise ceiling and permutation p per comparison.

    Args:
        brains (list[np.ndarray]): per-subject brain RDMs (condition, condition) for this ROI.
        m_rdm (dict): setup tag -> model RDM (condition, condition).
        setups (list[str]): setup tags to score.
        comps (list[tuple]): (name, meta, ref) permutation comparisons.
        ri (int): ROI index (seeds the resamples/permutations).
        n_boot (int): bootstrap resamples.
        n_perm (int): label permutations.

    Returns:
        dict: rho, rho_ci, ceiling, ceiling_kind, p_subj (per comparison, per subject).
    """
    lower, upper = noise_ceiling(brains)
    return {
        "rho":     {k: np.array([spearman(_utri(B), _utri(m_rdm[k])) for B in brains]) for k in setups},
        "rho_ci":  {k: boot_ci(brains, [m_rdm[k]], n_boot, 1000 * ri + si) for si, k in enumerate(setups)},
        "ceiling": (lower, upper), "ceiling_kind": "spearman",
        "p_subj":  {n: np.array([perm_diff_p(B, m_rdm[a], m_rdm[b], n_perm, (7000 + ci * 1000) * (ri + 1) + k2) for k2, B in enumerate(brains)])
                    for ci, (n, a, b) in enumerate(comps)},
    }

def load_things(par_no, threshold, stimuli):
    """Single-trial test-stimulus betas, condition + session labels, and image ids for one THINGS participant.

    Args:
        par_no (int): participant number.
        threshold (float): min single-trial noise ceiling for a voxel.
        stimuli (str): ignored; THINGS' only repeated set is the 100 test images.

    Returns:
        tuple: (betas, roi_masks, conditions, sessions, image_ids) with betas (trial, voxel) over test trials,
            roi_masks {roi: bool over the voxel axis}, conditions/sessions per trial, image_ids the sorted keys.
    """
    Y, _, roi_masks = load_roi_responses(par_no, threshold, ROIS)  # (trial, voxel); trial order == stimulus table row order
    stim = pd.read_csv(Path("data/external/brain_data") / f"sub-0{par_no}_StimulusMetadata.csv")
    test = stim.trial_type.to_numpy() == "test"
    key  = stim.concept.str.cat(stim.stimulus, sep="/").to_numpy()[test]
    uniques    = np.array(sorted(set(key)))
    conditions = pd.Categorical(key, categories=uniques).codes
    sessions   = stim.session.to_numpy()[test]
    return Y[test], roi_masks, conditions, sessions, uniques

def _laion_members(sub, roi):
    "Exact on-disk ROI names for one of the 12, matched by substring against what the subject has."
    avail   = sub.get_available_rois()
    members = [r for r in avail if any(k.lower() in r.lower() for k in LAION_ROI_MATCH[roi])]
    if not members: raise ValueError(f"no LAION ROI matches {roi} via {LAION_ROI_MATCH[roi]}; available: {avail}")
    return members

def load_laion(sid, threshold, stimuli, nc_desc, stage=True):
    "LAION-fMRI is not loaded here; bin/eval_brain_rsa_laion.py runs its RSA in a single pass."
    raise NotImplementedError("Use bin/eval_brain_rsa_laion.py for LAION.")

def dataset_reps(dataset, backbone):
    """Backbone features and an image-id -> row map for one dataset, in the model's input feature space.

    Args:
        dataset (str): things or laion.
        backbone (str): backbone key (see data/backbone_reps/backbones.json).

    Returns:
        tuple: (reps, id2idx) with reps (image, feature) and id2idx mapping an image id to its row.
    """
    backbones = json.load(open("data/backbone_reps/backbones.json"))
    if dataset == "things":
        rel = f"data/backbone_reps/things_{backbones[backbone]}.h5"
        p   = rel if Path(rel).exists() else hf_hub_download("candemircan/metalign", rel, repo_type="dataset")
        return load_backbone(p), {str(x).split("THINGS/")[-1]: i for i, x in enumerate(Things().images)}
    p     = Path(f"data/backbone_reps/laion_{backbones[backbone]}.h5")
    names = json.load(open("data/backbone_reps/laion_image_names.json"))
    return load_backbone(p), {n: i for i, n in enumerate(names)}

@call_parse
def main(
    dataset: str,               # things (laion goes through eval_brain_rsa_laion.py)
    backbone: str,              # backbone key (see data/backbone_reps/backbones.json)
    threshold: float = 0.1429,  # min ncsnr for a voxel; th2 primary (0.1005/0.1429/0.2294 = single-trial NC 1/2/5%)
    stimuli: str = "max",       # laion stimulus set; ignored for things
    setups: str = ALL_SETUPS,   # comma-separated setup tags (checkpoint tags; "base" is the raw encoder)
    n_boot: int = 1000,         # stimulus bootstrap resamples for the Spearman CI
    n_perm: int = 1000,         # label permutations for the meta-vs-base / meta-vs-multi significance
    centre: bool = False,       # centre every model rep on its mean image before the RDM; output gains a _c suffix
    force: bool = False,        # overwrite an existing npy
):
    "RSA (1-Pearson RDMs, Spearman rho) per ROI, with permutation significance and a Spearman noise ceiling."
    out = Path("data/evals/brain_rsa"); out.mkdir(parents=True, exist_ok=True)
    eval_file = out / f"{dataset}_{backbone}_{stimuli}{th_suffix(threshold)}{'_c' if centre else ''}.npy"
    if eval_file.exists() and not force:
        print(f"{eval_file} exists. Use --force to overwrite."); return

    setup_list = setups.split(",")
    comps      = comparisons(setup_list)
    reps, id2idx = dataset_reps(dataset, backbone)
    # saedirect is the CLIP task SAE's own latents: one backbone-independent reference, so always from CLIP reps
    model_feats  = {s: (reps if s == "base" else encode(dataset_reps(dataset, "clip")[0], s, "clip") if s == "saedirect" else encode(reps, s, backbone))
                    for s in setup_list}
    subjects     = THINGS_SUBJECTS if dataset == "things" else LAION_SUBJECTS
    load         = (lambda s: load_things(s, threshold, stimuli)) if dataset == "things" else (lambda s: load_laion(s, threshold, stimuli, ""))

    brdm, n_vox, image_ids = {}, {}, None
    for s in subjects:
        betas, mk, conditions, _, ids = load(s)
        if image_ids is None: image_ids = ids
        assert np.array_equal(ids, image_ids), f"subject {s} stimulus set differs"
        n_vox[s], brdm[s] = {roi: int(mk[roi].sum()) for roi in ROIS}, {}
        for roi in ROIS:
            if mk[roi].sum() < FLOOR: continue
            R = corr_rdm(avg_by_condition(betas[:, mk[roi]], conditions, len(image_ids)))
            if np.isfinite(R).all(): brdm[s][roi] = R  # drop degenerate ROI-subjects (constant pattern -> NaN corr)

    rows   = np.array([id2idx[i] for i in image_ids])
    m_rdm  = {k: model_rdm(v[rows], centre) for k, v in model_feats.items()}

    roi_out = {}
    for ri, roi in enumerate(ROIS):
        subs = [s for s in subjects if roi in brdm[s]]
        if len(subs) < 2: continue  # noise ceiling needs >= 2 subjects
        roi_out[roi] = roi_stats([brdm[s][roi] for s in subs], m_rdm, setup_list, comps, ri, n_boot, n_perm)
        roi_out[roi].update(n_vox={s: n_vox[s][roi] for s in subs}, subjects=subs)
    res = {"dataset": dataset, "backbone": backbone, "threshold": threshold, "stimuli": stimuli, "setups": setup_list,
           "metric": "correlation+spearman", "centre": centre, "n_stim": len(image_ids), "rois": roi_out}
    np.save(eval_file, res)
    print(f"saved {eval_file}: {len(roi_out)}/{len(ROIS)} ROIs, n_stim={len(image_ids)}")
