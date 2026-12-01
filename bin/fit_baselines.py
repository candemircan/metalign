"""Fit one low-rank / non-episodic baseline for one backbone and save it as a checkpoint.

The checkpoint matches the meta-learner format, so every `bin/eval_*.py` runs on it unchanged.
"""
import json
from pathlib import Path

import torch
from fastcore.script import call_parse
from torch import linalg

from metalign.data import h5_to_np, load_backbone
from metalign.model import MetaLearnerConfig, get_model
from metalign.sae import TopKSAE

_ = torch.set_grad_enabled(False)


def fit(setup, X, Y, rank, seed, ridge_alpha):
    """Fit one data-driven baseline and return the buffers its module needs.

    Args:
        setup (str): probe, randproj, pca, whiten, or nearestconcept.
        X (torch.Tensor): base features (n_images, x_sz).
        Y (torch.Tensor | None): SAE targets (n_images, n_targets); needed by probe and nearestconcept.
        rank (int): output rank for randproj, pca, whiten.
        seed (int): rng seed for randproj.
        ridge_alpha (float): L2 penalty for the probe map.

    Returns:
        dict: buffers keyed as the target module expects.
    """
    feat = X.shape[1]
    if setup == "probe":
        # single linear map onto the full SAE latent vector; rank <= feat, so any gain is pure format
        beta = linalg.solve(X.T @ X + ridge_alpha * torch.eye(feat), X.T @ Y)
        return {"mean": torch.zeros(feat), "W": beta}
    if setup == "randproj":
        g = torch.Generator().manual_seed(seed)
        return {"mean": torch.zeros(feat), "W": torch.randn(feat, rank, generator=g) / feat**0.5}
    if setup in ("pca", "whiten"):
        mean = X.mean(0)
        Xc = X - mean
        eigval, eigvec = linalg.eigh(Xc.T @ Xc / (len(X) - 1))  # ascending
        top = eigvec[:, -rank:]
        W = top / eigval[-rank:].clamp_min(1e-8).sqrt() if setup == "whiten" else top
        return {"mean": mean, "W": W}
    if setup == "nearestconcept":
        # concept c = images where latent c fires; prototype in feature space, target = mean latent vector
        mask = (Y != 0).float()
        counts = mask.sum(0)
        keep = counts > 0
        prototypes = (mask.T @ X)[keep] / counts[keep, None]
        targets = (mask.T @ Y)[keep] / counts[keep, None]
        return {"prototypes": prototypes, "targets": targets}
    raise ValueError(f"unknown setup {setup}")


def load_sae(source, ref):
    """Load a task SAE from either family and return SaeDirect buffers plus its own dense encoder.

    Args:
        source (str): "topksae" (local `data/checkpoints/sae/<ref>.pt`) or "prisma" (HF repo id or local weights.pt).
        ref (str): checkpoint name, HF repo id, or weights path.

    Returns:
        tuple: (buffers dict, dense_encode callable) where dense_encode(x) -> (n, d_sae) is the SAE's own output.
    """
    if source == "topksae":
        ckpt = torch.load(f"data/checkpoints/sae/{ref}.pt", weights_only=False)
        sae = TopKSAE(ckpt["config"]).cpu().eval(); sae.load_state_dict(ckpt["state_dict"])
        buffers = {"W_enc": sae.W_enc, "b_enc": sae.b_enc, "b_dec": sae.b_dec,
                   "scale": sae.scale, "k": torch.tensor(sae.cfg.k), "norm": torch.tensor(0)}
        def dense(x): pre, vals, idx = sae.encode(x); return torch.zeros_like(pre).scatter_(-1, idx, vals)
        return buffers, dense

    from huggingface_hub import hf_hub_download
    from vit_prisma.sae import SparseAutoencoder
    weights = ref if Path(ref).is_file() else hf_hub_download(ref, "weights.pt")
    _orig = torch.load; torch.load = lambda *a, **k: _orig(*a, **{**k, "map_location": "cpu"})  # vit_prisma's loader maps to CUDA on a CPU-only host
    sae = SparseAutoencoder.load_from_pretrained(weights).cpu().eval()  # no current_cfg: it forces the config.json path this SAE repo lacks (extract_sae.py loads it the same way)
    torch.load = _orig
    norm = {"none": 0, None: 0, "constant_norm_rescale": 1, "layer_norm": 2}[getattr(sae.cfg, "normalize_activations", "none")]
    buffers = {"W_enc": sae.W_enc, "b_enc": sae.b_enc, "b_dec": sae.b_dec,
               "scale": torch.ones(sae.W_enc.shape[0]), "k": torch.tensor(sae.activation_fn.k), "norm": torch.tensor(norm)}
    return buffers, lambda x: sae.encode(x)[1]


@call_parse
def main(
    setup: str,  # baseline: probe, randproj, pca, whiten, nearestconcept, saedirect
    backbone: str,  # clip, siglip2, dinov3, mae
    rank: int = 64,  # output rank for randproj/pca/whiten; set to the meta-learner effective rank
    seed: int = 0,  # rng seed for randproj
    features: str = "coco_train_sae-top_k-64-cls_only-layer_11-hook_resid_post",  # SAE targets for probe/nearestconcept, at data/sae/{features}.h5
    ridge_alpha: float = 1.0,  # L2 penalty for the probe map
    sae_source: str = "topksae",  # saedirect: "topksae" (local) or "prisma" (HF/vit_prisma)
    sae: str = "sae-top_k-64-cls_only-layer_11-hook_resid_post",  # saedirect: TopKSAE checkpoint name, or Prisma HF repo id / weights.pt path
    force: bool = False,  # overwrite an existing checkpoint
):
    "Fit `setup` for `backbone` on the coco train split and write data/checkpoints/[<setup>]_<backbone>/model.pt."
    out = Path(f"data/checkpoints/[{setup}]_{backbone}"); out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "model.pt"
    if ckpt_path.exists() and not force:
        print(f"{ckpt_path} already exists. Use --force to overwrite.")
        return

    model_name = json.load(Path("data/backbone_reps/backbones.json").open())[backbone]
    X = torch.from_numpy(load_backbone(f"data/backbone_reps/coco_train_{model_name}.h5")).float()

    if setup == "saedirect":
        buffers, dense = load_sae(sae_source, sae)
        num_dims = buffers["W_enc"].shape[1]
    else:
        Y = torch.from_numpy(h5_to_np(Path(f"data/sae/{features}.h5"), min_nonzero=120)).float() if setup in ("probe", "nearestconcept") else None
        buffers = fit(setup, X, Y, rank, seed, ridge_alpha)
        num_dims = buffers["targets" if setup == "nearestconcept" else "W"].shape[1]

    config = MetaLearnerConfig(x_sz=X.shape[1], num_dims=num_dims, model_type=setup)
    model = get_model(config).set(**buffers).eval()

    if setup == "saedirect":  # our tensor rerun must reproduce the source SAE's own encoder
        assert torch.allclose(model.encode(X[:256]), dense(X[:256]), atol=1e-4), "SaeDirect does not match the source SAE"

    torch.save({"config": config, "state_dict": model.state_dict(), "setup": setup, "backbone": backbone}, ckpt_path)
    print(f"wrote {ckpt_path} (num_dims={num_dims})")
