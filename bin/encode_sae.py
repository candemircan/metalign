from pathlib import Path

import h5py
import numpy as np
import torch
from fastcore.script import Param, call_parse
from tqdm import tqdm

from metalign.sae import TopKSAE

_ = torch.set_grad_enabled(False)


@call_parse
def main(
    dataset: Param(help="Dataset to encode", choices=['coco', 'things', 'levels']),
    checkpoint: str, # sparse autoencoder to apply, matched as data/checkpoints/sae/{checkpoint}.pt
    acts: str = None, # activation shards, matched as data/sae_acts/{dataset}_{split}_{acts}.*.h5. defaults to the encoder the SAE was fit on
    batch_size: int = 8192, # activations encoded per forward pass
    force: bool = False, # overwrite existing files
):
    """
    Encodes cached activations with a trained sparse autoencoder and writes them to `data/sae/`.

    The output matches the sparse layout `metalign.data.h5_to_np` reads, so the result drops straight into
    `bin/train.py` as a task distribution. The input scale the autoencoder was fit under travels in the
    checkpoint and `TopKSAE.encode` applies it, so every dataset is encoded on the scale of the fitting corpus.
    """
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    save_dir = Path("data/sae"); save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(f"data/checkpoints/sae/{checkpoint}.pt", weights_only=False)
    sae = TopKSAE(ckpt['config']).to(device).eval()
    sae.load_state_dict(ckpt['state_dict'])

    acts = acts or ckpt['args']['acts'].split('_', 2)[2]  # strip the fitting dataset and split off the shard name
    splits = ['train', 'eval'] if dataset == "coco" else ['']

    for split in splits:
        prefix = f"{dataset}_{split}_" if split else f"{dataset}_"
        save_path = save_dir / f"{prefix}{checkpoint}.h5"
        if save_path.exists() and not force:
            print(f"{save_path.name} already exists. Use --force to overwrite.")
            continue

        shards = sorted(Path("data/sae_acts").glob(f"{prefix}{acts}.*.h5"))
        assert shards, f"no activation shards matched data/sae_acts/{prefix}{acts}.*.h5"
        X = np.concatenate([h5py.File(p, 'r')['representations'][:] for p in shards])

        with h5py.File(save_path, 'w') as f:
            for start in tqdm(range(0, len(X), batch_size), desc=save_path.stem):
                x = torch.from_numpy(X[start:start + batch_size]).to(device).float()
                _, vals, idx = sae.encode(x)
                vals, idx = vals.cpu().numpy(), idx.cpu().numpy()

                for i in range(len(vals)):
                    nonzero = vals[i] > 0  # the top-k gate can select negative pre-activations, which relu zeroes
                    group = f.create_group(str(start + i))
                    group.create_dataset('indices', data=idx[i][nonzero])
                    group.create_dataset('activations', data=vals[i][nonzero])
