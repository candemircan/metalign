import math
from pathlib import Path
from pprint import pprint

import h5py
import numpy as np
import torch
import wandb
from einops import rearrange
from fastcore.script import bool_arg, call_parse

from metalign.sae import SAEConfig, TopKSAE, geometric_median

torch.set_float32_matmul_precision('high')


def load_shards(acts:str, device:str) -> torch.Tensor:
    """Concatenate the activation shards matching a name, in image order.

    Args:
        acts (str): Shard name, matched as `data/sae_acts/{acts}.*.h5`.
        device (str): Device the activations are held on.

    Returns:
        torch.Tensor: Activations (observation, d_in), kept in fp16.
    """
    shards = sorted(Path("data/sae_acts").glob(f"{acts}.*.h5"))
    assert shards, f"no activation shards matched data/sae_acts/{acts}.*.h5"
    return torch.from_numpy(np.concatenate([h5py.File(p, 'r')['representations'][:] for p in shards])).to(device)


@torch.no_grad()
def explained_variance(sae:TopKSAE, X:torch.Tensor, batch_size:int) -> float:
    """Fraction of variance the reconstruction explains, over every observation given.

    Both terms are taken in the scaled space the autoencoder works in, so the input scale cancels.

    Args:
        sae (TopKSAE): Autoencoder to evaluate.
        X (torch.Tensor): Raw activations (observation, d_in).
        batch_size (int): Observations per forward pass, since the pre-activations do not fit in one.

    Returns:
        float: 1 - residual variance / total variance.
    """
    chunks = range(0, len(X), batch_size)
    mu = sum(X[i:i + batch_size].float().sum(0) for i in chunks) / len(X) * sae.scale
    sse = sst = 0.
    for i in chunks:
        x = X[i:i + batch_size].float()
        _, mse, _ = sae(x)
        sse += mse[-1].item() * len(x)
        sst += (x * sae.scale - mu).pow(2).sum(-1).sum().item()
    return 1 - sse / sst


@call_parse
def main(
    acts: str = "imagenet_train_vit_base_patch16_dinov3.lvd1689m_l11_clsavg", # activation shards, matched as data/sae_acts/{acts}.*.h5
    val_acts: str = None, # held-out shards, matched the same way. defaults to the val split of `acts`
    name: str = None, # checkpoint name under data/checkpoints/sae. defaults to `acts`
    expansion: int = 32, # dictionary size as a multiple of the input dimensionality. 32 of 1536 is the 49,152 latents of the CLIP SAE
    k: int = 64, # number of active latents per image
    n_blocks: int = 2, # equally sized input blocks, each scaled on its own. 2 for a concatenated cls and mean patch token
    n_prefixes: int = 4, # nested dictionary prefixes below the full dictionary, each half the size of the next
    batch_size: int = 4096, # activations per step
    training_steps: int = 26900, # 110M activations at the default batch size, matching the CLIP SAE
    lr: float = 2e-4, # peak learning rate
    warmup_steps: int = 200, # linear warmup before cosine decay
    median_samples: int = 65536, # activations used to initialise the pre-encoder bias
    normalise: bool_arg = True, # scale every input block to a mean l2 norm of sqrt(d_block), putting encoders and blocks of different scale on one footing
    seed: int = 42, # random seed for reproducibility
    log_interval_steps: int = 100, # log metrics every N steps
    val_interval_steps: int = 1000, # measure held-out explained variance every N steps
    track_log: bool_arg = True, # whether to log to wandb
    project_name: str = "metalign-sae", # wandb project
):
    """
    train a top-k sparse autoencoder with a nested dictionary on cached residual stream activations.

    the whole activation matrix is held on the GPU, so a step costs two matrix multiplications and no host
    transfer. one A100 is enough; run several configurations side by side rather than sharding one of them.

    the imagenet val split is held out and never trained on, so the two explained variances can be compared.
    the corpus is small relative to the dictionary, so this is the check that the latents describe the encoder
    rather than these particular images.

    the reported explained variance is that of the full dictionary, measured in the scaled space. a per-block
    scale weights the blocks equally there, so this number is not comparable to one from a single-block run.
    """
    args = locals()
    pprint(args)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(seed)

    name = name or acts
    val_acts = val_acts or acts.replace('_train_', '_val_')
    checkpoint_dir = Path("data/checkpoints/sae"); checkpoint_dir.mkdir(parents=True, exist_ok=True)

    X     = load_shards(acts, device)  # kept in fp16, cast per batch
    X_val = load_shards(val_acts, device)
    print(f"{len(X):,} activations of dimensionality {X.shape[1]}, plus {len(X_val):,} held out")

    # the norms have to be taken in fp32: squared activations of this size overflow fp16
    norms = sum(rearrange(X[i:i + batch_size].float(), 'b (n d) -> b n d', n=n_blocks).norm(dim=-1).sum(0) for i in range(0, len(X), batch_size)) / len(X)
    scale = tuple((math.sqrt(X.shape[1] // n_blocks) / norms).tolist()) if normalise else (1.,) * n_blocks
    print(f"mean block norms {[round(n, 2) for n in norms.tolist()]}, input scales {[round(s, 5) for s in scale]}")

    d_sae = X.shape[1] * expansion
    cfg = SAEConfig(d_in=X.shape[1], expansion=expansion, k=k, scale=scale,
                    prefixes=tuple(d_sae // 2**i for i in range(n_prefixes, 0, -1)))
    sae = TopKSAE(cfg).to(device)
    sae.b_dec.data = geometric_median(X[torch.randperm(len(X), device=device)[:median_samples]].float() * sae.scale)

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.)
    schedule = lambda s: min(1., (s + 1) / warmup_steps) * 0.5 * (1 + math.cos(math.pi * s / training_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    if track_log: wandb.init(project=project_name, config=args, name=name, mode="offline")

    perm, pos = torch.randperm(len(X), device=device), 0
    for training_step in range(training_steps):
        if pos + batch_size > len(X): perm, pos = torch.randperm(len(X), device=device), 0
        x = X[perm[pos:pos + batch_size]].float(); pos += batch_size

        x_hat, mse, aux = sae(x)
        loss = mse.sum() + cfg.aux_coef * aux  # every prefix reconstructs the input, and the losses are summed with equal weight

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), max_norm=1.0)
        opt.step()
        sched.step()
        sae.unit_norm_decoder()

        if (training_step + 1) % log_interval_steps == 0:
            with torch.no_grad():
                # the batch is raw but the loss is scaled, and a variance scales with the square of its input
                ev = 1 - mse[-1] / ((x - x.mean(0)) * sae.scale).pow(2).sum(-1).mean()
                dead = (sae.steps_since_fired > cfg.dead_after).sum()
            log_dict = {
                "train/loss": loss.item(),
                "train/mse": mse[-1].item(),
                "train/prefix_mse": mse[:-1].sum().item(),
                "train/aux_loss": aux.item(),
                "train/explained_variance": ev.item(),
                "train/dead_latents": dead.item(),
                "train/lr": sched.get_last_lr()[0],
            }
            if track_log: wandb.log(log_dict, step=training_step)
            print(f"step {training_step + 1}: EV {ev:.4f}, MSE {mse[-1]:.5f}, dead {dead}")

        # a training explained variance that outruns the held-out one means the dictionary is fitting this corpus, not the encoder
        if (training_step + 1) % val_interval_steps == 0:
            sae.eval(); val_ev = explained_variance(sae, X_val, batch_size); sae.train()
            if track_log: wandb.log({"val/explained_variance": val_ev}, step=training_step)
            print(f"step {training_step + 1}: held-out EV {val_ev:.4f}")

    # dead latents cannot define a task, so record how many the run leaves usable
    sae.eval()
    train_ev = explained_variance(sae, X[torch.randperm(len(X), device=device)[:len(X_val)]], batch_size)
    val_ev   = explained_variance(sae, X_val, batch_size)
    dead     = (sae.steps_since_fired > cfg.dead_after).sum().item()
    print(f"final: EV {train_ev:.4f} train / {val_ev:.4f} held out, {cfg.d_sae - dead:,} of {cfg.d_sae:,} latents alive")

    torch.save({
        'state_dict': {n: v.cpu() for n, v in sae.state_dict().items()},
        'config': cfg, 'args': args,
        'explained_variance': train_ev, 'val_explained_variance': val_ev, 'dead_latents': dead,
    }, checkpoint_dir / f"{name}.pt")

    if track_log: wandb.finish()
