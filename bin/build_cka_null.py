"""Spectrum-matched random-projection CKA null for the geometry analysis.

Linear CKA is not invariant to invertible maps, so the meta-learner's CKA is only interpretable against a
null of projections that share its singular-value spectrum but not its orientation. Per backbone this draws
random orthonormal U, V, forms W = U diag(sigma) V^T with sigma the singular values of the learned embed
projection, applies it to the object reps, and records CKA with the human similarity embedding. Consumed by
bin/plot_geom.py as data/cache/cka_null_<backbone>.npy (one CKA value per draw).
"""
from pathlib import Path

import numpy as np
import torch
from einops import einsum
from fastcore.script import call_parse

from metalign.data import load_backbone, prepare_things_spose
from metalign.utils import calc_cka, fix_state_dict

_ = torch.set_grad_enabled(False)

BACKBONES = {
    "clip": "things_CLIP-ViT-B-32-DataComp.XL-s13B-b90K_sae-top_k-64-cls_only-layer_11-hook_resid_post_raw.h5",
    "siglip2": "things_vit_base_patch16_siglip_256.v2_webli.h5",
    "dinov3": "things_vit_base_patch16_dinov3.lvd1689m.h5",
    "mae": "things_webssl_mae300m_full2b_224.h5",
}

def meta_spectrum(backbone):
    """Singular values of the learned embed projection W = embed.weight[:, 1:] (x_sz, feature_dim)."""
    sd = fix_state_dict(torch.load(f"data/checkpoints/[main]_{backbone}/model.pt", weights_only=False)["state_dict"])
    return torch.linalg.svdvals(sd["embed.weight"][:, 1:].float())

@call_parse
def main(
    n_draws: int = 1000,  # size of the null pool per backbone; plot_geom subsamples N_NULL_DRAWS from it
    seed: int = 0,        # rng seed for the orthonormal draws
):
    "Write data/cache/cka_null_<backbone>.npy: CKA of spectrum-matched random projections vs the human embedding."
    cache = Path("data/cache"); cache.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    for backbone, rep_file in BACKBONES.items():
        category_reps, spose = prepare_things_spose(load_backbone(f"data/backbone_reps/{rep_file}"))
        s = meta_spectrum(backbone)
        d = s.shape[0]
        spose_b = spose.unsqueeze(0)
        pool = []
        for _ in range(n_draws):
            U = torch.linalg.qr(torch.randn(d, d, generator=g))[0]
            V = torch.linalg.qr(torch.randn(d, d, generator=g))[0]
            W = einsum(U, s, V, "o r, r, i r -> o i")   # U diag(s) Vᵀ: spectrum s, random orientation
            proj = (category_reps.float() @ W.T).unsqueeze(0)
            pool.append(calc_cka(proj, spose_b).item())
        np.save(cache / f"cka_null_{backbone}.npy", np.asarray(pool))
        print(f"{backbone}: {n_draws} draws, null CKA {np.mean(pool):.4f} [{np.percentile(pool, 2.5):.4f}, {np.percentile(pool, 97.5):.4f}]")
