"""Single-pass LAION-fMRI RSA (1-Pearson RDMs, Spearman rho).

The single-trial betas are identical across backbone and threshold; only voxel selection (threshold) and the
condition subset (stimulus mode) differ. So one job per stimulus mode downloads each subject's betas ONCE
(staged per session to local scratch, ROI-masked, deleted), keeps the retained patterns in memory, and
computes every threshold x backbone from them. Mirrors bin/eval_brain_rsa.py's THINGS pipeline.
"""
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from eval_brain_rsa import (
    ALL_SETUPS,
    FLOOR,
    LAION_SUBJECTS,
    NC_DESC_DEFAULT,
    ROIS,
    _laion_members,
    avg_by_condition,
    comparisons,
    corr_rdm,
    dataset_reps,
    extra_comparisons,
    model_rdm,
    nc_to_ncsnr,
    perm_ps,
    roi_stats,
    th_suffix,
)
from fastcore.script import call_parse

from metalign.utils import encode

LAION_SEL_DESC = "Noiseceiling12rep"  # selection always inverts the 12-rep ceiling to ncsnr (n=12); NoiseceilingAllrep mixes n

def prep_downloads(sid, nc_descs):
    "Fetch only the small CC0 files (ROI masks, R2mean for the rsquare brain mask, aggregate NC, trials) for one subject."
    from laion_fmri.download import download
    download(subject=sid, suffix="mask", extension="nii.gz")                         # ROI volume masks
    download(subject=sid, desc="R2mean", suffix="statmap", extension="nii.gz")       # rsquare brain-mask source (functional voxel axis)
    for d in nc_descs: download(subject=sid, desc=d, suffix="statmap", extension="nii.gz")   # aggregate noise ceilings
    download(subject=sid, suffix="trials", extension="tsv")                          # per-session trial tables (labels)

def load_subject(sid, stimuli, nc_descs, min_threshold, stage):
    """Retained single-trial betas for one LAION subject over the ROI-union voxels, with labels and per-voxel NC.

    Args:
        sid (str): BIDS subject id.
        stimuli (str): max (12-rep shared) or shared (all shared).
        nc_descs (list[str]): aggregate noise-ceiling desc tokens to cache; selection inverts LAION_SEL_DESC to ncsnr.
        min_threshold (float): loosest ncsnr threshold across the sweep (defines the retained voxel union).
        stage (bool): download each session's betas before reading and delete after.

    Returns:
        tuple: (betas, conditions, sessions, nc_union, roi_masks_union, image_ids) with betas (trial, union_vox),
            conditions/sessions per trial, nc_union {desc: nc per union voxel}, roi_masks_union {roi: bool over union},
            image_ids sorted.
    """
    import laion_fmri
    from laion_fmri.config import get_data_dir
    from laion_fmri.download import download
    prep_downloads(sid, nc_descs)
    sub = laion_fmri.load_subject(sid)
    sessions = list(sub.get_sessions())
    # per-session labels from the trials TSV; the label filename encodes the tier (shared_/shared_12rep_),
    # so we avoid sub.metadata (which needs the DUA-gated stimulus metadata CSV). The TSV row order already matches
    # the beta volume order; beta_index restarts at 0 every run, so sorting on it would interleave the runs.
    ti = {ses: sub.get_trial_info(ses) for ses in sessions}
    for ses, t in ti.items():
        assert t["run"].is_monotonic_increasing and t.groupby("run")["beta_index"].apply(lambda b: b.is_monotonic_increasing).all(), f"{sid} {ses}: trial rows out of order"
    labels = pd.concat([ti[ses]["label"] for ses in sessions], ignore_index=True)
    shared = labels[labels.str.startswith("shared_")]
    if stimuli == "max": shared = shared[shared.str.startswith("shared_12rep")]
    image_ids = np.array(sorted(shared.unique()))

    ncs       = {d: sub.get_noise_ceiling(desc=d, mask_source="rsquare") for d in nc_descs}
    roi_masks = {roi: sub.get_roi_mask(_laion_members(sub, roi), mask_source="rsquare") for roi in ROIS}
    pass_nc = nc_to_ncsnr(ncs[LAION_SEL_DESC], 12) > min_threshold   # selection: ncsnr from the 12-rep ceiling
    union   = np.zeros_like(pass_nc, dtype=bool)
    for roi in ROIS: union |= roi_masks[roi] & pass_nc

    dd   = Path(get_data_dir())
    want = {n: i for i, n in enumerate(image_ids)}
    bs, cs, ss = [], [], []
    for ses in sessions:
        if stage: download(subject=sid, ses=ses, desc="SingletrialBetas", suffix="statmap", extension="nii.gz")
        b   = sub.get_betas(session=ses, mask=union, streaming=True, mask_source="rsquare")
        b   = (b - b.mean(0)) / b.std(0)   # per-voxel z-score within the session before condition-averaging (LAION docs; the NC formula assumes unit session variance)
        lab = ti[ses]["label"].to_numpy()
        assert len(b) == len(lab), f"{sid} {ses}: betas {len(b)} != trials {len(lab)}"
        keep = np.array([lb in want for lb in lab])
        if keep.any():
            bs.append(b[keep]); cs += [want[lb] for lb in lab[keep]]; ss += [ses] * int(keep.sum())
        if stage:
            for f in dd.glob(f"**/{sid}_{ses}_*SingletrialBetas*statmap.nii.gz"): f.unlink()
    return (np.vstack(bs), np.array(cs), np.array(ss), {d: nc[union] for d, nc in ncs.items()},
            {roi: roi_masks[roi][union] for roi in ROIS}, image_ids)

_G = {}

def _roi_stats(job):
    """RSA statistics for one ROI of one backbone, read from the _G globals the fork inherited.

    Args:
        job (tuple): (roi index for the seeds, roi name, backbone name, setup tags, permutation comparisons, indexed extra comparisons).

    Returns:
        tuple: (roi, stats dict) or (roi, None) when fewer than 2 subjects have a finite RDM.
    """
    ri, roi, bb, setups, comps, xc = job
    brdm, n_vox = _G["brdm"], _G["n_vox"]
    ss = [s for s in _G["subs"] if roi in brdm[s]]
    if len(ss) < 2: return roi, None
    out = roi_stats([brdm[s][roi] for s in ss], _G["m_rdm"][bb], setups, comps, ri, _G["n_boot"], _G["n_perm"])
    out["p_subj"].update(perm_ps([brdm[s][roi] for s in ss], _G["m_rdm"][bb], xc, ri, _G["n_perm"]))
    out.update(n_vox={s: n_vox[s][roi] for s in ss}, subjects=ss)
    return roi, out

@call_parse
def main(
    stimuli: str = "max",                       # max (12-rep shared) or shared (all shared)
    thresholds: str = "0.1005,0.1429,0.2294",   # ncsnr sweep (single-trial NC 1/2/5%); brain RDMs recomputed per threshold from the same betas
    setups: str = ALL_SETUPS,                   # comma-separated setup tags (checkpoint tags; "base" is the raw encoder)
    n_boot: int = 1000,                         # stimulus bootstrap resamples for the Spearman CI
    n_perm: int = 1000,                         # label permutations for significance
    subjects: str = "",                         # comma-separated subset (default all 5); for validation runs
    centre: bool = False,                       # centre every model rep on its mean image before the RDM; outputs gain a _c suffix
    force: bool = False,                        # overwrite existing npy; without it, an existing npy gains only its missing setups and comparisons
):
    "LAION RSA (1-Pearson RDMs, Spearman rho): betas downloaded once/subject, all thresholds x backbones computed from them."
    out = Path("data/evals/brain_rsa"); out.mkdir(parents=True, exist_ok=True)
    ths        = [float(t) for t in thresholds.split(",")]
    setup_list = setups.split(",")
    comps      = comparisons(setup_list)
    xcomps     = extra_comparisons(setup_list)
    descs      = sorted(set(NC_DESC_DEFAULT.values()))              # cache every mode's NC; selection uses only the 12-rep ceiling
    subs       = subjects.split(",") if subjects else list(LAION_SUBJECTS)

    cache = Path("data/evals/brain_rsa_cache"); cache.mkdir(parents=True, exist_ok=True)
    data, image_ids = {}, None
    for sid in subs:
        cf = cache / f"laion_{sid}_minth{min(ths):g}.npz"
        if cf.exists():
            z = np.load(cf)
            assert f"nc_{LAION_SEL_DESC}" in z, f"{cf} lacks nc_{LAION_SEL_DESC}"
            pat, ids = z["pat"], z["ids"]
            ncu, rmu = nc_to_ncsnr(z[f"nc_{LAION_SEL_DESC}"], 12), {roi: z[f"rm_{roi}"] for roi in ROIS}
        else:
            betas, cond, sess, ncs, rmu, ids = load_subject(sid, "shared", descs, min(ths), stage=True)
            pat, ncu = avg_by_condition(betas, cond, len(ids)), nc_to_ncsnr(ncs[LAION_SEL_DESC], 12)
            np.savez(cf, pat=pat, ids=ids, **{f"nc_{d}": v for d, v in ncs.items()},
                     **{f"rm_{roi}": rmu[roi] for roi in ROIS})
        if stimuli == "max":                                        # the 12-rep conditions keep the same trials, so their means are unchanged
            keep = np.char.startswith(ids, "shared_12rep")
            pat, ids = pat[keep], ids[keep]
        if image_ids is None: image_ids = ids
        assert np.array_equal(ids, image_ids), f"{sid} stimulus set differs"
        data[sid] = (pat, ncu, rmu)
        print(f"{sid}: {pat.shape[0]} conditions x {pat.shape[1]} union voxels", flush=True)

    backbones = json.load(open("data/backbone_reps/backbones.json"))
    m_rdm = {}
    for bb in backbones:
        reps, id2idx = dataset_reps("laion", bb)
        rows = np.array([id2idx[i] for i in image_ids])
        # saedirect is the CLIP task SAE's own latents: one backbone-independent reference, so always from CLIP reps
        m_rdm[bb] = {s: model_rdm((reps if s == "base" else encode(dataset_reps("laion", "clip")[0], s, "clip") if s == "saedirect" else encode(reps, s, bb))[rows], centre)
                     for s in setup_list}

    for th in ths:
        suffix = th_suffix(th)
        brdm, n_vox = {}, {}
        for sid, (pat, ncu, rmu) in data.items():
            n_vox[sid], brdm[sid] = {roi: int((rmu[roi] & (ncu > th)).sum()) for roi in ROIS}, {}
            for roi in ROIS:
                vox = rmu[roi] & (ncu > th)
                if vox.sum() < FLOOR: continue
                R = corr_rdm(pat[:, vox])
                if np.isfinite(R).all(): brdm[sid][roi] = R
        _G.update(brdm=brdm, n_vox=n_vox, m_rdm=m_rdm, subs=subs, n_boot=n_boot, n_perm=n_perm)
        with get_context("fork").Pool(min(len(ROIS), int(os.environ["SLURM_CPUS_PER_TASK"]))) as pool:
          for bb in backbones:
            eval_file = out / f"laion_{bb}_{stimuli}{suffix}{'_c' if centre else ''}.npy"
            old = np.load(eval_file, allow_pickle=True).item() if eval_file.exists() and not force else None
            sl  = [s for s in setup_list if s not in old["setups"]] if old else setup_list
            have = set(next(iter(old["rois"].values()))["p_subj"]) if old else set()
            xc  = [c for c in xcomps if c[1] not in have]
            if not sl and not xc: print(f"{eval_file} exists"); continue
            cp  = [] if old else comps                              # an existing file keeps its main comparisons; missing extras are added
            roi_out = {roi: r for roi, r in pool.map(_roi_stats, [(ri, roi, bb, sl, cp, xc) for ri, roi in enumerate(ROIS)]) if r}
            if old:
                assert roi_out.keys() == old["rois"].keys(), f"{eval_file}: ROI set differs"
                for roi, r in roi_out.items():
                    assert r["subjects"] == old["rois"][roi]["subjects"], f"{eval_file} {roi}: subjects differ"
                    old["rois"][roi]["rho"].update(r["rho"]); old["rois"][roi]["rho_ci"].update(r["rho_ci"]); old["rois"][roi]["p_subj"].update(r["p_subj"])
                old["setups"] += sl; res = old
            else:
                res = {"dataset": "laion", "backbone": bb, "threshold": th, "stimuli": stimuli, "setups": setup_list,
                       "metric": "correlation+spearman", "centre": centre, "n_stim": len(image_ids), "rois": roi_out}
            np.save(eval_file, res); print(f"saved {eval_file}: {len(roi_out)}/{len(ROIS)} ROIs", flush=True)
