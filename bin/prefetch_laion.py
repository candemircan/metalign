"""Login-node prefetch for the LAION feature extraction.

The compute nodes of the cluster have no internet, so the DUA stimulus images and the backbone/SAE weights must be
fetched here (login node) first; the compute job then reads them from disk / HF_HOME only.
"""
import os

from fastcore.script import call_parse


@call_parse
def main(data_dir: str):  # laion_fmri data directory; persisted so the compute job's load_stimuli() finds it
    "Download the DUA stimulus images and warm the backbone + SAE weight caches."
    from laion_fmri.config import dataset_initialize
    from laion_fmri.download import accept_license, download_stimuli
    os.makedirs(data_dir, exist_ok=True)
    dataset_initialize(data_dir)
    accept_license()
    download_stimuli()

    import timm
    for m in ("hf_hub:timm/vit_base_patch16_dinov3.lvd1689m", "hf_hub:timm/vit_base_patch16_siglip_256.v2_webli"):
        timm.create_model(m, pretrained=True, num_classes=0)

    import functools

    import torch
    from huggingface_hub import hf_hub_download
    from vit_prisma.models.weight_conversion import (
        download_pretrained_from_hf,
        remove_open_clip_prefix,
    )
    from vit_prisma.sae import SparseAutoencoder
    w = hf_hub_download("Prisma-Multimodal/sae-top_k-64-cls_only-layer_11-hook_resid_post", "weights.pt")
    orig = torch.load                                              # SAE was saved from GPU; force CPU on this login node
    torch.load = functools.partial(orig, map_location="cpu")
    sae = SparseAutoencoder.load_from_pretrained(w, current_cfg={"device": "cpu"})
    torch.load = orig
    repo = remove_open_clip_prefix(sae.cfg.model_name)            # cache the two CLIP files the offline compute job reads
    download_pretrained_from_hf(repo, filename="open_clip_config.json")
    download_pretrained_from_hf(repo, filename="open_clip_pytorch_model.bin")
    print("prefetch done")
