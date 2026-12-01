"""
low-rank / non-episodic baselines for the geometry, brain and behaviour analyses.

each baseline is a fitted map with the same `encode(x) -> (n, dim)` interface and checkpoint format
as the meta-learner, so every eval script runs on it unchanged. fitting lives in `bin/fit_baselines.py`;
this module holds only the modules and their `encode`.
"""
__all__ = ["Baseline", "LinearBaseline", "NearestConcept", "SaeDirect", "get_baseline"]

import torch
from einops import einsum
from torch import nn


class Baseline(nn.Module):
    """Shared load/save for baselines whose buffer shapes are known only at fit time.

    `load_state_dict` re-registers every buffer from the checkpoint, so a module built from a bare
    `MetaLearnerConfig` (which carries no baseline-specific shapes) still loads through `get_model`.
    """
    def __init__(self, c): super().__init__(); self.c = c
    def set(self, **buffers):
        for k, v in buffers.items(): self.register_buffer(k, v.detach().float())
        return self
    def load_state_dict(self, state_dict, strict=True, assign=False):
        for k, v in state_dict.items(): self.register_buffer(k, v.clone())


class LinearBaseline(Baseline):
    """`encode(x) = (x - mean) @ W`. Covers `probe`, `randproj`, `pca`, `whiten`.

    rank of the output is bounded by `W.shape[1]` and by the map's column rank.

    Buffers:
        mean (torch.Tensor): feature-wise centering (x_sz,); zeros for probe and randproj.
        W (torch.Tensor): linear map (x_sz, dim).
    """
    def encode(self, x:torch.Tensor) -> torch.Tensor:
        """x (torch.Tensor): backbone features (n_images, x_sz). Returns (n_images, dim)."""
        return (x - self.mean) @ self.W


class NearestConcept(Baseline):
    """Nearest-training-concept baseline.

    Each image takes the mean target vector of the training concept whose base-feature prototype is
    nearest. output rank is bounded by the number of distinct concepts.

    Buffers:
        prototypes (torch.Tensor): concept centroids in base-feature space (n_concepts, x_sz).
        targets (torch.Tensor): concept mean target vectors (n_concepts, dim).
    """
    def encode(self, x:torch.Tensor) -> torch.Tensor:
        """x (torch.Tensor): backbone features (n_images, x_sz). Returns (n_images, dim)."""
        nearest = torch.cdist(x, self.prototypes).argmin(dim=1)  # (n_images,)
        return self.targets[nearest]


class SaeDirect(Baseline):
    """SAE latents used directly: the task-SAE encoder applied to `x`.

    Valid where `x` is the SAE's input activations (the CLIP backbone reps are the main SAE's input).
    Reruns the top-k gate with pure tensors, so no SAE object rides in the checkpoint. The one place the
    supported SAEs differ is the input normalisation: `metalign.sae.TopKSAE` folds it into the diagonal
    `scale`; vit_prisma applies a runtime function, selected here by `norm`.

    Buffers:
        W_enc (torch.Tensor): encoder weight (x_sz, d_sae).
        b_enc (torch.Tensor): encoder bias (d_sae,).
        b_dec (torch.Tensor): pre-encoder bias (x_sz,).
        scale (torch.Tensor): per-feature input scale (x_sz,); ones under a runtime norm.
        k (torch.Tensor): scalar top-k.
        norm (torch.Tensor): 0 none, 1 constant_norm_rescale, 2 layer_norm (vit_prisma modes).
    """
    def encode(self, x:torch.Tensor) -> torch.Tensor:
        """x (torch.Tensor): raw encoder activations (n_images, x_sz). Returns dense latents (n_images, d_sae)."""
        if int(self.norm) == 1:   x = x * (x.shape[-1] ** 0.5 / x.norm(dim=-1, keepdim=True))
        elif int(self.norm) == 2: x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
        pre = einsum(x * self.scale - self.b_dec, self.W_enc, "n d, d s -> n s") + self.b_enc
        vals, idx = pre.topk(int(self.k), dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals.relu())


_BASELINES = {"probe": LinearBaseline, "randproj": LinearBaseline, "pca": LinearBaseline,
              "whiten": LinearBaseline, "nearestconcept": NearestConcept, "saedirect": SaeDirect}

def get_baseline(c) -> Baseline:
    """Instantiate the baseline class named by `c.model_type`."""
    return _BASELINES[c.model_type](c)


if __name__ == "__main__":
    from fastcore.script import call_parse

    from metalign.model import MetaLearnerConfig, get_model
    from metalign.utils import fix_state_dict

    @call_parse
    def main():
        "round-trip every baseline through get_model + fix_state_dict on random tensors."
        n, x_sz = 20, 32

        def roundtrip(c, **buffers):
            m = get_model(c).set(**buffers)
            ckpt = {k: v.clone() for k, v in m.state_dict().items()}
            m2 = get_model(c); m2.load_state_dict(fix_state_dict(ckpt)); m2.eval()
            return m2.encode(torch.randn(n, x_sz))

        # probe: map onto more targets than features, so rank is capped by x_sz (pure format)
        n_tgt = 100
        rep = roundtrip(MetaLearnerConfig(x_sz=x_sz, model_type="probe"), mean=torch.zeros(x_sz), W=torch.randn(x_sz, n_tgt))
        assert rep.shape == (n, n_tgt)
        assert torch.linalg.matrix_rank(rep) <= x_sz

        # randproj / pca / whiten: rank capped by the target rank
        rank = 8
        for setup in ["randproj", "pca", "whiten"]:
            rep = roundtrip(MetaLearnerConfig(x_sz=x_sz, model_type=setup), mean=torch.randn(x_sz), W=torch.randn(x_sz, rank))
            assert rep.shape == (n, rank), setup
            assert torch.linalg.matrix_rank(rep) <= rank, setup

        # nearestconcept: rank capped by the number of distinct concepts hit
        n_concepts, dim = 12, 50
        rep = roundtrip(MetaLearnerConfig(x_sz=x_sz, model_type="nearestconcept"),
                        prototypes=torch.randn(n_concepts, x_sz), targets=torch.randn(n_concepts, dim))
        assert rep.shape == (n, dim)
        assert torch.linalg.matrix_rank(rep) <= min(n_concepts, dim)

        # saedirect: dense top-k latents, k non-zeros per row, every normalisation mode
        d_sae, k = 256, 4
        for norm in (0, 1, 2):
            rep = roundtrip(MetaLearnerConfig(x_sz=x_sz, model_type="saedirect"),
                            W_enc=torch.randn(x_sz, d_sae), b_enc=torch.randn(d_sae), b_dec=torch.randn(x_sz),
                            scale=torch.ones(x_sz), k=torch.tensor(k), norm=torch.tensor(norm))
            assert rep.shape == (n, d_sae)
            assert ((rep != 0).sum(dim=1) <= k).all()
