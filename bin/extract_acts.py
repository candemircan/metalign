import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from pathlib import Path

import h5py
import numpy as np
import timm
import torch
from fastcore.script import Param, call_parse
from torch.utils.data import DataLoader
from tqdm import tqdm

from metalign.data import DATASET_MAKERS

_ = torch.set_grad_enabled(False)


@call_parse
def main(
    dataset: Param(help="Dataset to use", choices=['imagenet', 'coco', 'things', 'levels']),
    repo_id: str = "timm/vit_base_patch16_dinov3.lvd1689m", # timm model whose residual stream is read
    layer: int = 11, # transformer block whose output is taken, i.e. the residual stream before the final norm
    tokens: Param(help="Tokens read out of the residual stream", choices=['cls', 'clsavg']) = 'clsavg',
    batch_size: int = 512, # batch size for the forward pass
    shard: int = 0, # index of the shard this process writes
    n_shards: int = 1, # total number of shards. images are split contiguously, so shards concatenate back in order
    force: bool = False, # overwrite an existing shard
):
    """
    Extracts residual stream activations and saves them to `data/sae_acts/`.

    These feed `bin/train_sae.py` (from ImageNet, whose val split is held out) and `bin/encode_sae.py` (from the evaluation image sets).
    The hook reads the residual stream directly, matching the `hook_resid_post` convention the CLIP SAE was
    trained under, so no final layer norm is applied.

    `cls` takes the CLS token alone. `clsavg` concatenates it with the mean patch token, doubling the
    dimensionality. Register tokens sit between the two in the sequence and enter neither.
    """
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    save_dir = Path("data/sae_acts"); save_dir.mkdir(parents=True, exist_ok=True)
    model_name = repo_id.split('/')[-1]
    splits = {'coco': ['train', 'eval'], 'imagenet': ['train', 'val']}.get(dataset, [''])

    model = timm.create_model(f"hf_hub:{repo_id}", pretrained=True, num_classes=0).to(device).eval()
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)

    resid = {}
    model.blocks[layer].register_forward_hook(lambda m, inputs, out: resid.__setitem__('x', out))

    for split in splits:
        prefix = f"{dataset}_{split}_" if split else f"{dataset}_"
        # zero padded so that the shards sort back into image order when globbed
        save_path = save_dir / f"{prefix}{model_name}_l{layer}_{tokens}.{shard:03d}of{n_shards}.h5"
        if save_path.exists() and not force:
            print(f"{save_path.name} already exists. Use --force to overwrite.")
            continue

        ds = DATASET_MAKERS[dataset](transform=transform, split=split)
        bounds = np.linspace(0, len(ds.images), n_shards + 1).astype(int)
        ds.images = ds.images[bounds[shard]:bounds[shard + 1]]

        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=min(8, os.cpu_count()), pin_memory=True)

        with h5py.File(save_path, 'w') as f:
            # fp16 and no compression: this is a large intermediate that gets read back onto the GPU in one go
            dset = f.create_dataset('representations', shape=(len(ds), model.embed_dim * (2 if tokens == 'clsavg' else 1)), dtype=np.float16)
            offset = 0
            for batch in tqdm(dl, desc=save_path.stem):
                images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device, non_blocking=True)
                model.forward_features(images)
                x = resid['x']
                # the prefix tokens are the CLS token and the registers, so patches start after them
                rep = x[:, 0] if tokens == 'cls' else torch.cat([x[:, 0], x[:, model.num_prefix_tokens:].mean(1)], -1)
                rep = rep.half().cpu().numpy()
                dset[offset:offset + len(rep)] = rep
                offset += len(rep)
