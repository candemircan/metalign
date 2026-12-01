"""
top-k sparse autoencoder, used to turn a pretrained encoder's residual stream into a task distribution
"""

__all__ = ["SAEConfig", "TopKSAE", "geometric_median"]

from dataclasses import dataclass

import torch
from einops import einsum
from fastcore.script import call_parse
from torch import nn


@dataclass
class SAEConfig:
    """
    Configuration for `TopKSAE`.

    The defaults match the CLIP SAE the main task distribution was built from
    (Prisma-Multimodal/sae-top_k-64-cls_only-layer_11-hook_resid_post).
    """
    d_in:int             = 768
    expansion:int        = 64
    k:int                = 64
    k_aux:int            = 512   # number of dead latents entering the auxiliary loss
    aux_coef:float       = 1/32  # weight of the auxiliary loss
    dead_after:int       = 5000  # steps a latent may go without firing before it counts as dead
    scale:float|tuple    = 1.0   # input activations are multiplied by this before encoding, so latent magnitudes are comparable across encoders. one value per equally sized input block
    prefixes:tuple       = ()    # nested dictionary prefixes trained alongside the full dictionary, ascending

    @property
    def d_sae(self) -> int: return self.d_in * self.expansion


def geometric_median(x:torch.Tensor, n_iter:int = 100, tol:float = 1e-5) -> torch.Tensor:
    """
    Weiszfeld's algorithm. Used to initialise the pre-encoder bias.

    Args:
        x (torch.Tensor): Samples (observation, feature)
        n_iter (int): Maximum number of iterations.
        tol (float): Stop once an update moves the estimate less than this.

    Returns:
        torch.Tensor: Geometric median (feature)
    """
    mu = x.mean(0)
    for _ in range(n_iter):
        w = 1 / (x - mu).norm(dim=1).clamp_min(tol)
        new = (x * w[:, None]).sum(0) / w.sum()
        if (new - mu).norm() < tol: return new
        mu = new
    return mu


class TopKSAE(nn.Module):
    """
    Top-k sparse autoencoder, Gao et al. (2025), https://arxiv.org/abs/2406.04093, with the nested dictionary
    of Matryoshka SAEs, Bussmann et al. (2025), https://arxiv.org/abs/2503.17547.

    The top-k gate sets sparsity directly, so the loss carries no L1 term (Eq. 2). Latents that stop
    firing are revived by the auxiliary loss of Section 3.2.

    `cfg.scale` multiplies the input, with one value per equally sized input block. A single value is a global
    scale, which the model is equivariant to: it scales `b_dec`, `b_enc` and the latent values by the same
    factor, and leaves the selected latents and the explained variance untouched. Normalising the input
    therefore puts latent magnitudes of different encoders on one scale without changing the vocabulary, which
    matters because encoders differ by more than an order of magnitude in residual stream norm. Several values
    instead reweight the reconstruction loss between blocks. That is the point when the input concatenates a
    CLS token and a mean patch token, whose norms differ: under one scale the larger block would dominate the
    loss and the dictionary would describe it alone. A per-block scale costs no expressivity, since it is an
    invertible diagonal map that `W_enc` can absorb, and it leaves the geometry within a block untouched.

    `cfg.prefixes` lists nested dictionary prefixes, trained alongside the full dictionary. Each prefix
    reconstructs the input from its own latents only, so early latents have to be useful on their own and
    absorb the coarse structure. An empty tuple recovers the plain top-k autoencoder.
    """

    def __init__(self, cfg:SAEConfig):
        super().__init__()
        self.cfg = cfg
        self.W_enc = nn.Parameter(torch.empty(cfg.d_in, cfg.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))
        self.W_dec = nn.Parameter(torch.empty(cfg.d_sae, cfg.d_in))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_in))
        self.register_buffer("steps_since_fired", torch.zeros(cfg.d_sae))
        # both derive from the config, so they stay out of the state dict and checkpoints of either kind load
        scales = torch.as_tensor(cfg.scale, dtype=torch.float32).flatten()
        self.register_buffer("scale", scales.repeat_interleave(cfg.d_in // len(scales)), persistent=False)
        self.register_buffer("prefixes", torch.tensor(tuple(cfg.prefixes) + (cfg.d_sae,)), persistent=False)

        nn.init.kaiming_uniform_(self.W_dec)
        self.unit_norm_decoder()
        self.W_enc.data = self.W_dec.data.T.clone()  # encoder starts as the decoder transpose

    @torch.no_grad()
    def unit_norm_decoder(self): self.W_dec.data /= self.W_dec.data.norm(dim=-1, keepdim=True)

    def encode(self, x:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The stored input scale is applied here, so callers always pass raw encoder activations.

        Args:
            x (torch.Tensor): Encoder activations (observation, d_in)

        Returns:
            tuple: pre-activations (observation, d_sae), latent activations (observation, k), latent indices (observation, k)
        """
        pre = einsum(x * self.scale - self.b_dec, self.W_enc, "b d, d s -> b s") + self.b_enc
        vals, idx = pre.topk(self.cfg.k, dim=-1)
        return pre, vals.relu(), idx

    def decode(self, vals:torch.Tensor, idx:torch.Tensor) -> torch.Tensor:
        """
        Args:
            vals (torch.Tensor): Latent activations (observation, k)
            idx (torch.Tensor): Latent indices (observation, k)

        Returns:
            torch.Tensor: Reconstruction (observation, d_in)
        """
        # gathering k decoder rows costs the same memory as a dense latent vector, at d_sae/k fewer multiplications
        return einsum(vals, self.W_dec[idx], "b k, b k d -> b d") + self.b_dec

    def aux_loss(self, pre:torch.Tensor, resid:torch.Tensor) -> torch.Tensor:
        """
        Reconstruct the residual from dead latents only, so that they receive gradient again.

        Args:
            pre (torch.Tensor): Pre-activations (observation, d_sae)
            resid (torch.Tensor): Reconstruction residual (observation, d_in)

        Returns:
            torch.Tensor: Scalar loss, zero until at least `k_aux` latents are dead.
        """
        dead = self.steps_since_fired > self.cfg.dead_after
        if dead.sum() < self.cfg.k_aux: return resid.new_zeros(())
        vals, idx = pre.masked_fill(~dead, -torch.inf).topk(self.cfg.k_aux, dim=-1)
        # k_aux is large, so scatter into a dense latent vector rather than gather k_aux decoder rows
        return (resid - torch.zeros_like(pre).scatter_(-1, idx, vals.relu()) @ self.W_dec).pow(2).sum(-1).mean()

    @torch.no_grad()
    def track_dead(self, idx:torch.Tensor):
        "Ages every latent by one step, resetting those that fired."
        self.steps_since_fired += 1
        self.steps_since_fired[idx.flatten()] = 0

    def forward(self, x:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x (torch.Tensor): Encoder activations (observation, d_in)

        Returns:
            tuple: reconstruction (observation, d_in), reconstruction loss per prefix (prefix), auxiliary loss. The reconstruction and the losses live in the scaled space, and the last prefix is the full dictionary.
        """
        pre, vals, idx = self.encode(x)
        x = x * self.scale  # the reconstruction target is the scaled input, since `encode` scaled it
        # the decoder rows are gathered once and shared by every prefix, which costs one gather rather than one per prefix
        rows  = self.W_dec[idx]
        x_hat = einsum(vals[:, None] * (idx[:, None] < self.prefixes[:, None]), rows, "b p k, b k d -> b p d") + self.b_dec
        aux = self.aux_loss(pre, x - x_hat[:, -1].detach())
        if self.training: self.track_dead(idx)
        return x_hat[:, -1], (x[:, None] - x_hat).pow(2).sum(-1).mean(0), aux


if __name__ == "__main__":

    @call_parse
    def main():
        torch.manual_seed(0)

        cfg = SAEConfig(d_in=16, expansion=4, k=3, k_aux=2, dead_after=0)
        sae = TopKSAE(cfg)
        assert cfg.d_sae == 64
        assert torch.allclose(sae.W_dec.norm(dim=-1), torch.ones(cfg.d_sae))
        assert torch.allclose(sae.W_enc, sae.W_dec.T)

        x = torch.randn(8, cfg.d_in)
        x_hat, mse, aux = sae(x)
        assert x_hat.shape == x.shape
        assert mse.shape == (1,) and aux.shape == ()
        assert aux == 0, "nothing is dead on the first step"

        pre, vals, idx = sae.encode(x)
        assert pre.shape == (8, cfg.d_sae) and vals.shape == (8, cfg.k) and idx.shape == (8, cfg.k)
        assert (vals >= 0).all()
        assert torch.allclose(sae.decode(vals, idx), x_hat)

        # latents that did not fire have aged, so the auxiliary loss now has something to revive
        assert (sae.steps_since_fired > 0).sum() >= cfg.k_aux
        _, _, aux = sae(x)
        assert aux > 0

        sae.W_dec.data *= 3
        sae.unit_norm_decoder()
        assert torch.allclose(sae.W_dec.norm(dim=-1), torch.ones(cfg.d_sae))

        # the stored scale undoes an input rescale, so activations of any magnitude give the same latents
        c = 40.
        scaled = TopKSAE(SAEConfig(d_in=16, expansion=4, k=3, k_aux=2, dead_after=0, scale=1 / c))
        scaled.load_state_dict(sae.state_dict())
        _, vals, idx = sae.encode(x)
        _, vals_c, idx_c = scaled.encode(x * c)
        assert (idx == idx_c).all()
        assert torch.allclose(vals, vals_c, atol=1e-4)

        # a per-block scale undoes a rescale of one block only, which one global scale cannot do
        blocked = TopKSAE(SAEConfig(d_in=16, expansion=4, k=3, k_aux=2, dead_after=0, scale=(1., 1 / c)))
        blocked.load_state_dict(sae.state_dict())
        assert (blocked.scale == torch.tensor([1.] * 8 + [1 / c] * 8)).all()
        _, vals_b, idx_b = blocked.encode(torch.cat([x[:, :8], x[:, 8:] * c], -1))
        assert (idx == idx_b).all()
        assert torch.allclose(vals, vals_b, atol=1e-4)
        assert "scale" not in blocked.state_dict() and "prefixes" not in blocked.state_dict(), "both derive from the config"

        # nested prefixes add one reconstruction each, and the last one is the full dictionary
        mat = TopKSAE(SAEConfig(d_in=16, expansion=4, k=3, k_aux=2, dead_after=0, prefixes=(16, 32)))
        assert (mat.prefixes == torch.tensor([16, 32, 64])).all()
        x_hat, mse, _ = mat(x)
        assert mse.shape == (3,)
        pre, vals, idx = mat.encode(x)
        assert torch.allclose(mat.decode(vals, idx), x_hat)
        assert torch.allclose(mse[-1], (x - x_hat).pow(2).sum(-1).mean())
        # a prefix reconstruction sees its own latents only, so zeroing the rest changes nothing
        assert torch.allclose(mse[0], (x - mat.decode(vals * (idx < 16), idx)).pow(2).sum(-1).mean())

        centre = torch.tensor([3., -2.])
        assert torch.allclose(geometric_median(torch.randn(8192, 2) + centre), centre, atol=0.1)
