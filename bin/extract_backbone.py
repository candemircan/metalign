import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from pathlib import Path

import h5py
import timm
import torch
from fastcore.script import Param, call_parse
from timm.models.vision_transformer import _create_vision_transformer
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from metalign.data import DATASET_MAKERS

_ = torch.set_grad_enabled(False)


def _extract_and_save(model, dl, save_path, device):
    "helper function to extract features and save them to an HDF5 file."
    with h5py.File(save_path, 'w') as f:
        total_samples, feature_dim = len(dl.dataset), None
        h5_dset = None
        
        for i, batch in enumerate(tqdm(dl, desc=f"Extracting to {save_path.name}")):
            inputs = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device, non_blocking=True)
            features = model(inputs).cpu().numpy()
            
            if h5_dset is None:
                feature_dim = features.shape[1]
                h5_dset = f.create_dataset('representations', shape=(total_samples, feature_dim), dtype=features.dtype, compression='gzip')
            
            start_idx = i * dl.batch_size
            end_idx = start_idx + features.shape[0]
            h5_dset[start_idx:end_idx] = features

@call_parse
def main(
    dataset: Param(help="Dataset to use", choices=['things', 'thingsplus', 'coco', 'levels', 'laion']),
    repo_id: str, # Repository ID on the Hub (e.g., "timm/vit_base_patch16_224")
    batch_size: int = 512, # Batch size for feature extraction
    force: bool = False, # Overwrite existing files if True
):
    """
    Extracts features from a timm or hf model and saves them to `data/backbone_reps/`.
    
    The timm implementation simply does a forward pass through the model with no classification head. 
    timm internally handles what the features are for a given model (e.g. siglip2 has its own attention pooling, whereas DINOv3 doesn't).

    The hf implementation assumes that 1) there is a CLS token at index 0, and 2) extracts the mean of the patch tokens (no CLS)
    """

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    class LambdaModel(torch.nn.Module):
        def __init__(self, func): super().__init__(); self.func = func
        def forward(self, x): return self.func(x)

    if repo_id.startswith("timm/"):
        model_name = f"hf_hub:{repo_id}"
        model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
        data_config = timm.data.resolve_model_data_config(model)
        transform = timm.data.create_transform(**data_config, is_training=False)
    elif repo_id.startswith("webssl/"):
        weights_path = Path(f"data/external/{repo_id.split('/')[-1]}.pth")
        vit = _create_vision_transformer('vit_large_patch16_224.mae', patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4.0)
        vit.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        vit = vit.to(device).eval()

        class WebSSLModel(torch.nn.Module):
            def __init__(self, vit): super().__init__(); self.vit = vit
            def forward(self, x): return self.vit.forward_features(x)[:, 1:].mean(dim=1)

        model = WebSSLModel(vit)
        data_config = timm.data.resolve_model_data_config(vit)
        transform = timm.data.create_transform(**data_config, is_training=False)
    else:
        processor = AutoImageProcessor.from_pretrained(repo_id)
        hf_model = AutoModel.from_pretrained(repo_id).to(device).eval()

        model = torch.nn.Sequential(hf_model,LambdaModel(lambda out: out.last_hidden_state[:, 1:].mean(dim=1)))
        transform = lambda img: processor(images=img, return_tensors="pt")['pixel_values'].squeeze(0)
    
    file_model_name = repo_id.split('/')[-1]
    save_dir = Path("data/backbone_reps")
    save_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "coco": splits = ['train', 'eval']
    else: splits = ['']
    
    for split in splits:
        fname = f"{dataset}_{split}_{file_model_name}.h5" if split else f"{dataset}_{file_model_name}.h5"
        save_path = save_dir / fname
        if save_path.exists() and not force:
            print(f"{save_path.name} already exists. Use --force to overwrite.")
            continue

        ds = DATASET_MAKERS[dataset](transform=transform, split=split)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=min(4, os.cpu_count()), pin_memory=True)
        _extract_and_save(model, dl, save_path, device)
