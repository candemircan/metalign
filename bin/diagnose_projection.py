"""Singular spectrum, effective rank, and condition number of each learned projection."""
import json
from pathlib import Path

import numpy as np
import torch
from fastcore.script import call_parse
from huggingface_hub import hf_hub_download

from metalign.utils import fix_state_dict

BACKBONES = ["clip", "siglip2", "dinov3", "mae"]
EXPERIMENTS = ["main", "static_linear"]


def load_projection(ckpt_rel: str) -> torch.Tensor:
    """Learned projection weight of a checkpoint.

    Args:
        ckpt_rel (str): repo-relative path to model.pt, as stored in best_models.json.

    Returns:
        torch.Tensor: projection weight (out_dim, in_dim). For the meta-learner this is the
            feature block of `embed`; column 0 (the magnitude channel, zero at encode) is dropped.
    """
    path = hf_hub_download("candemircan/metalign", ckpt_rel, repo_type="dataset")
    ckpt = torch.load(path, weights_only=False)
    sd = fix_state_dict(ckpt["state_dict"])
    if ckpt["config"].model_type == "static_linear":
        return sd["proj.weight"]
    return sd["embed.weight"][:, 1:]


def spectrum_stats(W: torch.Tensor):
    """Singular values and rank/conditioning summaries of a weight matrix.

    Args:
        W (torch.Tensor): projection weight (out_dim, in_dim).

    Returns:
        tuple: (singular_values, effective_rank, numerical_rank, sigma_min, sigma_max, condition_number).
    """
    s = torch.linalg.svdvals(W.float()).numpy()
    p = s / s.sum()
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))  # Roy & Vetterli 2007, "The effective rank"
    tol = s.max() * max(W.shape) * np.finfo(np.float32).eps  # numpy.linalg.matrix_rank default
    num_rank = int((s > tol).sum())
    return s, eff_rank, num_rank, float(s.min()), float(s.max()), float(s.max() / s.min())


@call_parse
def main():
    "Report the singular spectrum, effective/numerical rank, and condition number of each projection."
    best = json.load((Path("data/checkpoints") / "best_models.json").open())
    out = Path("data/evals/diagnostics")
    out.mkdir(parents=True, exist_ok=True)

    spectra = {}
    print(f"{'model':>18} {'shape':>12} {'eff_rank':>9} {'num_rank':>9} {'sigma_min':>11} {'sigma_max':>11} {'cond':>12}")
    for exp in EXPERIMENTS:
        for bb in BACKBONES:
            W = load_projection(best[f"[{exp}]"][bb])
            s, eff_rank, num_rank, s_min, s_max, cond = spectrum_stats(W)
            name = f"{exp}_{bb}"
            spectra[name] = s
            print(f"{name:>18} {str(tuple(W.shape)):>12} {eff_rank:>9.1f} {num_rank:>9d} {s_min:>11.4g} {s_max:>11.4g} {cond:>12.1f}")

    np.savez(out / "projection_spectra.npz", **spectra)
    print(f"\nspectra saved to {out / 'projection_spectra.npz'}")
