"""
common datasets and processing utils  used throughout the project
"""

__all__ = ["ImageDataset", "Things", "Coco", "ImageNet", "Laion", "h5_to_np", "count_removed_latents", "FunctionDataset", "prepare_things_spose", "load_backbone", "Levels", "prepare_levels", "DATASET_MAKERS"]

import json
import os
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .constants import (
    NUM_COCO_TRAIN_IMAGES,
    NUM_IMAGENET_TRAIN_IMAGES,
    NUM_IMAGENET_VAL_IMAGES,
    NUM_THINGS_CATEGORIES,
    NUM_THINGS_IMAGES,
)


def h5_to_np(features_path: Path,
                min_nonzero: int = 1,
                return_col_indices: bool = False,
                ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Convert features from h5 file to numpy array.

    Handles two formats:
    1. Sparse SAE format with activations and indices
    2. Dense raw activations format where each image is stored directly under numeric keys

    For sparse format, features are sparse over observations but high dimensional.
    Only non-zero features and their indices are stored in the h5 file.
    We convert to numpy array, filling in zeros for missing indices.
    If a column has less than `min_nonzero` non-zero features, it is removed.

    Sparse format:
    ```
    {
        "0": {
            "activations": [...], # the features for the first image
            "indices": [...] # the indices of the non-zero features
        },
        ...
    }
    ```

    Dense format:
    ```
    {
        "0": [...], # dense feature vector for first image
        "1": [...], # dense feature vector for second image
        ...
    }
    ```

    The ordering is based on e.g. `sorted("data/external/THINGS/*/*jpg)` or `sorted("data/external/coco/train2017/*.jpg")`, depending on the dataset.

    Args:
        features_path: Path to the h5 file with the features.
        min_nonzero: Minimum number of non-zero activations per column to keep it in the final array. The default is such that any column that is all 0s is removed.
        return_col_indices: If True, return (activations, col_indices) tuple.
    """

    with h5py.File(features_path, 'r') as features_h5:
        # check if this is sparse format (has activations/indices) or dense format
        first_key = str(0)
        if first_key in features_h5:
            first_item = features_h5[first_key]
            if isinstance(first_item, h5py.Group) and "activations" in first_item and "indices" in first_item:
                # sparse format
                indices = []
                for k in features_h5.keys():
                    indices.extend(features_h5[k]["indices"][:].tolist())

                num_cols = max(indices) + 1 if indices else 0
                activations = np.zeros((len(features_h5), num_cols), dtype=np.float32)

                for img in range(len(features_h5)):
                    img_id = str(img)
                    h5_activations = features_h5[img_id]["activations"][:]
                    indices = features_h5[img_id]["indices"][:]
                    filler_activations = np.zeros(num_cols, dtype=np.float32)
                    if indices.size > 0:
                        filler_activations[indices.astype(np.int64)] = h5_activations
                    activations[img, :] = filler_activations
            else:
                # dense format - raw activations stored directly
                keys = sorted([int(k) for k in features_h5.keys() if k.isdigit()])
                activations = np.array([features_h5[str(key)][:] for key in keys], dtype=np.float32)
        else:
            raise ValueError(f"No data found in h5 file {features_path}")

    # remove columns with less than min_nonzero non-zero activations
    if activations.shape[1] > 0:
        non_zero_counts = np.count_nonzero(activations, axis=0)
        keep_mask = non_zero_counts >= min_nonzero
        col_indices = np.where(keep_mask)[0]
        activations = activations[:, keep_mask]
    else:
        col_indices = np.array([], dtype=np.intp)

    if return_col_indices: return activations, col_indices
    return activations


def count_removed_latents(features_path: Path, min_nonzero: int = 120) -> tuple[int, int]:
    """Columns dropped by the non-zero-count filter for one feature file, read without densifying.

    Args:
        features_path: Path to the h5 feature file.
        min_nonzero: Columns with fewer non-zero activations than this are dropped.

    Returns:
        (removed, total) column counts.
    """
    with h5py.File(features_path, 'r') as f:
        first = f[str(0)]
        if isinstance(first, h5py.Group) and "activations" in first and "indices" in first:
            idx = np.concatenate([f[k]["indices"][:] for k in f.keys()]) if len(f) else np.array([], dtype=np.int64)
            total = int(idx.max()) + 1 if idx.size else 0
            counts = np.bincount(idx.astype(np.int64), minlength=total)
        else:
            keys = sorted(int(k) for k in f.keys() if k.isdigit())
            total = f[str(keys[0])].shape[0]
            counts = np.zeros(total, dtype=np.int64)
            for k in keys: counts += f[str(k)][:] != 0
    return int((counts < min_nonzero).sum()), total


class ImageDataset(Dataset):
    """
    A generic image dataset that can handle different directory structures.
    Images are sorted by name.

    Uses torchvision transforms to process PIL images.
    """

    def __init__(self, root: Path, glob_pattern: str = "*.jpg", total_images: int | None = None, transform=None):
        self.images = sorted(root.glob(glob_pattern))
        self.transform = transform

        if total_images is not None:
            assert len(self.images) == total_images, f"Expected {total_images} images, found {len(self.images)} in {root} with pattern {glob_pattern}"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        with Image.open(img_path) as image:
            image = image.convert('RGB')
            if self.transform is not None: return self.transform(image)
            return image

class Things(ImageDataset):
    """
    The THINGS dataset, which contains images of objects.

    The images are expected to be in the format `data/external/THINGS/{category}/{image}.jpg`, which matches the original structure of the THINGS dataset.
    """

    def __init__(self, root: Path = Path("data/external/THINGS"), total_images: int = NUM_THINGS_IMAGES, transform=None):
        super().__init__(root=root, glob_pattern="*/*.jpg", total_images=total_images, transform=transform)


class Coco(ImageDataset):
    """
    The COCO dataset, which contains images of objects.

    The images are expected to be in the format `data/external/coco/{split}/{image}.jpg`, which matches the original structure of the COCO dataset.
    """

    def __init__(self, root: Path = Path("data/external/coco"), train: bool = True, transform=None):
        if train:
            super().__init__(root=root / "train2017", glob_pattern="*.jpg", total_images=NUM_COCO_TRAIN_IMAGES, transform=transform)
        else:
            # for eval, manually set images from val and test directories
            self.transform = transform
            val_images = sorted((root / "val2017").glob("*.jpg"))
            test_images = sorted((root / "test2017").glob("*.jpg"))
            self.images = val_images + test_images

class ImageNet(ImageDataset):
    """
    ImageNet-1k, the corpus sparse autoencoders are fit on. The val split is held out to check for memorisation.

    The images are expected in the format `data/external/imagenet/{split}/{synset}/{image}.JPEG`, which matches the layout `bin/get_data.sh` produces.
    """

    def __init__(self, root: Path = Path("data/external/imagenet"), split: str = "train", transform=None):
        total_images = NUM_IMAGENET_TRAIN_IMAGES if split == "train" else NUM_IMAGENET_VAL_IMAGES
        super().__init__(root=root / split, glob_pattern="*/*.JPEG", total_images=total_images, transform=transform)

class Levels(ImageDataset):
    """
    This is an odd-one-out similarity dataset that uses a subset of the ImageNet dataset.
    The class will identify the relevant images from data/external/levels.pkl and load them from the local imagenet directory.
    """

    def __init__(self, root: Path = Path("data/external"), transform=None):
        with open(root / "levels.pkl", "rb") as f:
            levels = pickle.load(f)
        
        image_names = []
        for values in levels.values():
            for trial in values:
                image_names.append(trial["image1Path"])
                image_names.append(trial["image2Path"])
                image_names.append(trial["image3Path"])

        unique_image_names = {img.split(".")[0] for img in image_names}
        
        # find matching images in local imagenet directory
        imagenet_root = root / "imagenet"
        train_root = imagenet_root / "train"    
        all_image_paths = train_root.glob("*/*.JPEG")
        
        # filter to only include images that match our required image names
        self.images = []
        self.image_keys = []
        for img_path in all_image_paths:
            if img_path.stem in unique_image_names:
                self.images.append(img_path)
                self.image_keys.append(str(img_path).split("/")[-1])
        
        # sort images and keys together based on keys to ensure consistent ordering
        sorted_pairs = sorted(zip(self.image_keys, self.images))
        self.image_keys, self.images = [list(t) for t in zip(*sorted_pairs)]
        self.transform = transform

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        with Image.open(img_path) as image:
            image = image.convert('RGB')
            if self.transform is not None: return self.transform(image)
            return image


class FunctionDataset(Dataset):
    "episode-based dataset for given features, optimized for DataLoader usage."
    def __init__(self, inputs: np.ndarray, features_path: Path,
                 seq_len: int = 120, min_nonzero: int = 120, train_dims: list = None, epoch_size: int = None, episodes_per_dim: int = None,
                 n_task_dims: int = None, dim_seed: int = 0):
        X = torch.tensor(inputs, dtype=torch.float32)

        Y_np, col_indices = h5_to_np(features_path, min_nonzero=min_nonzero, return_col_indices=True)
        Y = torch.from_numpy(Y_np)

        self.X, self.Y = X, Y
        self.feature_dim = self.X.shape[1]
        self.num_functions = self.Y.shape[1]
        self.seq_len = seq_len
        self.epoch_size = epoch_size
        self.episodes_per_dim = episodes_per_dim

        # detect if this is dense (raw) or sparse (SAE) features
        # for sparse features, most values are 0
        # for dense features, all values are non-zero
        sparsity = (self.Y == 0).float().mean()

        # heuristic: if more than 50% are zeros, treat as sparse
        # with SAE feautres sparsity is way higher than 50%
        # and with raw features sparsity is ~ 0
        self.is_sparse = sparsity > 0.5

        # pre-compute medians for dense features to avoid repeated computation
        if not self.is_sparse: self.medians = torch.median(self.Y, dim=0).values

        if train_dims is not None:    self.train_dims = train_dims
        elif n_task_dims is not None: self.train_dims = self._subsample_dims(n_task_dims, dim_seed)
        else:                         self.train_dims = list(range(self.num_functions))

    def _subsample_dims(self, n: int, seed: int) -> list:
        """Positions of a seed-reproducible subset of `n` task dimensions.

        Args:
            n: Number of task dimensions to keep.
            seed: RNG seed; equal seeds give equal subsets.
        """
        return np.sort(np.random.default_rng(seed).choice(self.num_functions, size=n, replace=False)).tolist()

    def __len__(self):
        if self.episodes_per_dim is not None: return len(self.train_dims) * self.episodes_per_dim
        if self.epoch_size is not None: return self.epoch_size
        return 2**31 - 1 # effectively infinite for training (when epoch is not set)

    def __getitem__(self, idx):
        if self.episodes_per_dim is not None: dim = self.train_dims[idx // self.episodes_per_dim]
        else: dim = self.train_dims[torch.randint(0, len(self.train_dims), (1,)).item()]
        return self._sample_episode(dim)
        
    def _sample_episode(self, dim: int):
        y_dim = self.Y[:, dim]

        std_dev = self.seq_len / 20.0 # with a sequence length of 120, this gives a decent but not too exeggerated of a spread
        n_pos = int(torch.normal(mean=torch.tensor(self.seq_len / 2), std=torch.tensor(std_dev)).round().clamp(0, self.seq_len).item())
        n_neg = self.seq_len - n_pos

        if self.is_sparse:
            # sparse features: positive = non-zero, negative = zero
            pos_mask = y_dim != 0
            neg_mask = ~pos_mask
        else:
            # dense features: positive = above median, negative = below median
            # use pre-computed median instead of computing each time
            median_val = self.medians[dim]
            pos_mask = y_dim > median_val
            neg_mask = y_dim <= median_val

        pos_indices = torch.where(pos_mask)[0]
        neg_indices = torch.where(neg_mask)[0]


        # normal sampling
        n_pos = min(n_pos, len(pos_indices))
        n_neg = min(n_neg, len(neg_indices))

        pos_sample_indices = pos_indices[torch.randperm(len(pos_indices))[:n_pos]]
        neg_sample_indices = neg_indices[torch.randperm(len(neg_indices))[:n_neg]]

        indices = torch.cat([pos_sample_indices, neg_sample_indices])
        indices = indices[torch.randperm(len(indices)).long()]

        X_episode = self.X[indices]
        raw_values = self.Y[indices, dim]

        if self.is_sparse:
            # sparse: positive = non-zero, magnitude is the value itself
            Y_episode = (raw_values != 0).float()
            Y_magnitude = raw_values.clone()
        else:
            # dense: positive = above median, magnitude is signed distance from median
            Y_episode = (raw_values > median_val).float()
            Y_magnitude = raw_values - median_val

        return X_episode, Y_episode, Y_magnitude


class ImageFunctionDataset(Dataset):
    """Per-image dataset for StaticLinear: returns labels for all SAE dims per image (no episode structure)."""
    def __init__(self, inputs:np.ndarray, Y:np.ndarray, is_sparse:bool,
                 medians:torch.Tensor|None=None, mag_stds:torch.Tensor|None=None):
        self.X = torch.tensor(inputs, dtype=torch.float32)
        self.Y = torch.from_numpy(Y)
        self.is_sparse = is_sparse
        if not is_sparse: self.medians = medians if medians is not None else torch.median(self.Y, dim=0).values

        # per-function magnitude std for normalization (computed from training, reused for eval)
        if mag_stds is not None:
            self.mag_stds = mag_stds
        elif is_sparse:
            stds = []
            for d in range(self.Y.shape[1]):
                vals = self.Y[:, d]
                nz = vals[vals != 0]
                stds.append(nz.std().item() if len(nz) > 1 else 1.0)
            self.mag_stds = torch.tensor(stds, dtype=torch.float32)
        else:
            self.mag_stds = (self.Y - self.medians.unsqueeze(0)).std(dim=0)
        self.mag_stds = self.mag_stds.clamp(min=1e-8)

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        y = self.Y[idx]
        if self.is_sparse:
            return self.X[idx], (y != 0).float(), y / self.mag_stds
        return self.X[idx], (y > self.medians).float(), (y - self.medians) / self.mag_stds


def prepare_things_spose(
    representations: np.ndarray,
    data_root: Path = Path("data/external"),
    return_tensors: str = "pt",
) -> tuple[torch.Tensor, torch.Tensor] | tuple[np.ndarray, np.ndarray]:
    """
    Match the representations from the backbone with the SPoSE embeddings for the THINGS dataset.

    Only use the first image of each category. The ordering is done based on the `unique_id.txt` file, which matches `spose_embedding_66d_sorted.txt`

    Args:
        representations: Directly loaded from `load_backbone(h5_path)`.
        data_root: The root directory of the THINGS dataset, which contains the images and the unique_id.txt file.
        return_tensors: The type of tensors to return, can be "pt" for PyTorch tensors or "np" for NumPy arrays.
    """
    img_names = sorted((data_root / "THINGS").glob("*/*.jpg"))
    unique_ids = [line.strip() for line in open(data_root / "unique_id.txt", "r")]

    assert all(img_name.parent.name in unique_ids for img_name in img_names), "Not all parent folders in img_names are in unique_ids"

    img_idx = []
    parent_name_list = [img_name.parent.name for img_name in img_names]
    
    for unique_id in unique_ids:
        img_idx.append(parent_name_list.index(unique_id)) # always gets the first item

    assert 0 in img_idx, "The first image must be in there"
    assert len(img_idx) == NUM_THINGS_CATEGORIES, f"Expected {NUM_THINGS_CATEGORIES} categories, found {len(img_idx)}"

    X = representations[img_idx]
    Y = np.loadtxt(data_root / "spose_embedding_66d_sorted.txt").astype(np.float32)

    if return_tensors == "pt": X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    elif return_tensors == "np": pass
    else: raise ValueError(f"Unknown return_tensors type: {return_tensors}. Must be 'pt' or 'np'.")
    
    return X, Y


def load_backbone(file_path: str) -> np.ndarray:
    """
    some backbone reps are saved under the key 'representations', while others (e.g. SAE raw format) have individual datasets with numeric keys. this function handles both cases.
    """
    with h5py.File(file_path, 'r') as f:
        if 'representations' in f: return f['representations'][:]
        else:
            # handle SAE raw format: data stored as individual datasets with numeric keys
            keys = sorted([int(k) for k in f.keys() if k.isdigit()])
            reps = []
            for key in keys:
                reps.append(f[str(key)][:])
            return np.array(reps)


def prepare_levels(
    representations: np.ndarray,
    data_root: Path = Path("data/external"),
    return_tensors: str = "pt",
) -> tuple[torch.Tensor, list] | tuple[np.ndarray, list]:
    """
    Prepare the levels odd-one-out dataset by matching backbone representations to trials.

    Assumes representations are extracted in the same order as the Levels dataset class would provide them.
    The Levels class sorts images by their keys, so we need to map trial images to the correct indices.

    Args:
        representations: Directly loaded backbone representations.
        data_root: The root directory containing levels.pkl.
        return_tensors: The type of tensors to return, can be "pt" for PyTorch tensors or "np" for NumPy arrays.

    Returns:
        representations: The backbone representations for all unique images
        trials: List of trial dictionaries with image indices and ground truth
    """
    with open(data_root / "levels.pkl", "rb") as f:
        levels = pickle.load(f)
    
    # collect all unique image names and create the same ordering as Levels class
    image_names = []
    for participant_data in levels.values():
        for trial in participant_data:
            image_names.extend([trial["image1Path"], trial["image2Path"], trial["image3Path"]])
    
    # get unique image keys (without .JPEG extension) and sort them
    unique_image_keys = sorted(set(img.split(".")[0] for img in image_names))
    
    # create mapping from image key to representation index
    image_key_to_idx = {key: idx for idx, key in enumerate(unique_image_keys)}
    
    # the representations should be in the same order as unique_image_keys
    X = representations[:len(unique_image_keys)]
    
    # prepare trials with indices and ground truth
    trials = []
    for participant_id, participant_data in levels.items():
        for trial in participant_data:
            if trial.get('exp_trial_type') == 'exp_trial':  # only experimental trials
                img1_key = trial["image1Path"].split(".")[0]
                img2_key = trial["image2Path"].split(".")[0]
                img3_key = trial["image3Path"].split(".")[0]
                selected_key = trial["selected_image"].split(".")[0]
                
                if all(key in image_key_to_idx for key in [img1_key, img2_key, img3_key]):
                    img_indices = [
                        image_key_to_idx[img1_key],
                        image_key_to_idx[img2_key], 
                        image_key_to_idx[img3_key]
                    ]
                    
                    # find which position the selected image is in
                    if selected_key == img1_key: selected_idx = 0
                    elif selected_key == img2_key: selected_idx = 1
                    elif selected_key == img3_key: selected_idx = 2
                    else: continue  # skip if selected image not in triplet
                    
                    trials.append({
                        'images': img_indices,
                        'selected': selected_idx,
                        'triplet_type': trial.get('triplet_type'),
                        'participant_id': participant_id
                    })
    
    if return_tensors == "pt": X = torch.from_numpy(X)
    elif return_tensors == "np": pass
    else: raise ValueError(f"Unknown return_tensors type: {return_tensors}. Must be 'pt' or 'np'.")

    return X, trials


class Laion(Dataset):
    """LAION-fMRI shared stimulus images, from the laion_fmri package HDF5, in sorted image-name order.

    Requires the stimulus images downloaded locally (`download_stimuli()`). The image-name order is written
    to `names_out` so a downstream feature file (rows in this order) maps back to image names.
    """
    def __init__(self, transform=None, names_out: Path = Path("data/backbone_reps/laion_image_names.json")):
        import laion_fmri
        stim = laion_fmri.load_stimuli()
        self.names = sorted(stim.images.names())
        stim.close()
        self.transform = transform
        names_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = names_out.with_suffix(f".json.{os.getpid()}.tmp")     # per-process tmp: concurrent extractors don't clobber
        json.dump(self.names, open(tmp, "w")); tmp.replace(names_out)
        self._images = None  # opened lazily per worker; the HDF5 handle is not picklable

    def _imgs(self):
        if self._images is None:
            import laion_fmri
            self._images = laion_fmri.load_stimuli().images
        return self._images

    def __len__(self): return len(self.names)

    def __getitem__(self, idx):
        img = self._imgs().get(self.names[idx], as_displayed=True).convert("RGB")
        return self.transform(img) if self.transform is not None else img


DATASET_MAKERS = {
    'things':   lambda **kwargs: Things(transform=kwargs['transform']),
    'coco':     lambda **kwargs: Coco(train=kwargs['split']=='train', transform=kwargs['transform']),
    'levels':   lambda **kwargs: Levels(transform=kwargs['transform']),
    'imagenet': lambda **kwargs: ImageNet(split=kwargs['split'], transform=kwargs['transform']),
    'laion':    lambda **kwargs: Laion(transform=kwargs['transform']),
}


if __name__ == "__main__":
    import tempfile

    from torchvision import transforms

    def _test_transform():
        """Simple transform for testing"""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            lambda img: img.convert('RGB') if img.mode != 'RGB' else img,
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def setup_things_root(tmp_path: Path) -> Path:
        """Create a dummy THINGS dataset directory."""
        root = tmp_path / "THINGS"
        category1 = root / "category1"
        category2 = root / "category2"
        category1.mkdir(parents=True)
        category2.mkdir()

        # Create dummy images
        Image.new("RGB", (100, 100), color="red").save(category1 / "image1.jpg")
        Image.new("RGB", (100, 100), color="green").save(category1 / "image2.jpg")
        Image.new("RGB", (100, 100), color="blue").save(category2 / "image3.jpg")
        
        return root

    def test_things_dataset(things_root: Path):
        dataset = Things(root=things_root, total_images=3, transform=_test_transform())
        
        assert len(dataset) == 3
        
        image = dataset[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)

        image_2 = dataset[2]
        assert isinstance(image_2, torch.Tensor)
        assert image_2.shape == (3, 224, 224)

    def test_things_dataset_with_custom_transform(things_root: Path):
        
        # Create a custom transform that resizes to a different size
        custom_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])
        
        dataset = Things(root=things_root, total_images=3, transform=custom_transform)
        
        assert len(dataset) == 3
        
        image = dataset[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 128, 128)  # Should be the custom size

    def test_things_dataset_no_transform(things_root: Path):
        """Test Things dataset with no transform - should return PIL images."""
        dataset = Things(root=things_root, total_images=3, transform=None)
        
        assert len(dataset) == 3
        
        result = dataset[0]  # Should return PIL image when no transform is provided
        assert isinstance(result, Image.Image)
        assert result.size == (100, 100)  # Original image size

    def test_coco_dataset(tmp_path: Path):
        
        root = tmp_path / "coco"
        train_root = root / "train2017"
        train_root.mkdir(parents=True)
        
        Image.new("RGB", (100, 100), color="red").save(train_root / "image1.jpg")
        Image.new("RGB", (100, 100), color="green").save(train_root / "image2.jpg")
        
        dataset = Coco(root=root, train=True, transform=_test_transform())
        assert len(dataset) == 2
        
        image = dataset[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)

    def test_image_dataset(tmp_path: Path):
        root = tmp_path / "images"
        root.mkdir()
        
        Image.new("RGB", (50, 50), color="blue").save(root / "test.jpg")
        Image.new("RGB", (50, 50), color="yellow").save(root / "test2.jpg")
        
        dataset = ImageDataset(root=root, glob_pattern="*.jpg", total_images=2, transform=_test_transform())
        assert len(dataset) == 2
        
        image = dataset[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)

    def test_test_transform():
        transform = _test_transform()
        
        rgb_img = Image.new("RGB", (300, 300), color="red")
        tensor = transform(rgb_img)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        
        rgba_img = Image.new("RGBA", (300, 300), color="blue")
        tensor = transform(rgba_img)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_h5_to_np_sparse_format(tmp_path: Path):
        """Test h5_to_np with sparse SAE format (original behavior)."""
        data_root = tmp_path / "sae"
        data_root.mkdir(exist_ok=True)
        
        test_file = data_root / "test_model.h5"
        
        with h5py.File(test_file, 'w') as f:
            f.create_group("0")
            f["0"].create_dataset("activations", data=[1.0, 2.0, 3.0])
            f["0"].create_dataset("indices", data=[0, 2, 4])
            
            f.create_group("1")
            f["1"].create_dataset("activations", data=[4.0, 5.0])
            f["1"].create_dataset("indices", data=[1, 3])
        
        result = h5_to_np(test_file, min_nonzero=1)
        
        assert result.shape[0] == 2
        assert result[0, 0] == 1.0
        assert result[0, 2] == 2.0
        assert result[0, 4] == 3.0
        assert result[1, 1] == 4.0
        assert result[1, 3] == 5.0

    def test_h5_to_np_dense_format(tmp_path: Path):
        """Test h5_to_np with dense raw activations format."""
        data_root = tmp_path / "backbone_reps"
        data_root.mkdir(exist_ok=True)
        
        test_file = data_root / "test_raw_model.h5"
        
        # Create dense activations
        dense_data = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0]
        ], dtype=np.float32)
        
        with h5py.File(test_file, 'w') as f:
            for i in range(3):
                f.create_dataset(str(i), data=dense_data[i])
        
        result = h5_to_np(test_file, min_nonzero=1)
        
        assert result.shape == (3, 4)
        np.testing.assert_array_equal(result, dense_data)

    def test_h5_to_np_dense_format_with_filtering(tmp_path: Path):
        """Test h5_to_np dense format with min_nonzero filtering."""
        data_root = tmp_path / "backbone_reps"
        data_root.mkdir(exist_ok=True)
        
        test_file = data_root / "test_raw_filtered.h5"
        
        # Create dense data where some columns have zeros
        dense_data = np.array([
            [1.0, 0.0, 3.0, 4.0],
            [5.0, 0.0, 7.0, 8.0],
            [9.0, 0.0, 11.0, 0.0]  # last column has one zero
        ], dtype=np.float32)
        
        with h5py.File(test_file, 'w') as f:
            for i in range(3):
                f.create_dataset(str(i), data=dense_data[i])
        
        # Filter out columns with less than 3 non-zero values
        result = h5_to_np(test_file, min_nonzero=3)
        
        # Should keep columns 0 and 2 (both have 3 non-zero values)
        # Column 1 has 0 non-zero values, column 3 has 2 non-zero values
        expected = dense_data[:, [0, 2]]
        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result, expected)

    def test_function_dataset_sparse(tmp_path: Path):
        """Test FunctionDataset with sparse features (SAE format)."""
        # Create dummy inputs
        inputs = np.random.rand(100, 10).astype(np.float32)
        
        # Create dummy h5 file with sparse activations
        features_path = tmp_path / "features_sparse.h5"
        with h5py.File(features_path, 'w') as f:
            for i in range(100):
                g = f.create_group(str(i))
                # Simulate sparse activations
                if i % 2 == 0:
                    g.create_dataset("activations", data=[1.0, 2.0])
                    g.create_dataset("indices", data=[i % 5, (i+1) % 5]) # Use modulo 5 to ensure columns get reused
                else:
                    g.create_dataset("activations", data=[])
                    g.create_dataset("indices", data=[])

        dataset = FunctionDataset(
            inputs=inputs,
            features_path=features_path,
            seq_len=20,
            epoch_size=50,
            min_nonzero=1
        )

        assert len(dataset) == 50
        assert dataset.feature_dim == 10
        assert dataset.num_functions > 0
        assert dataset.is_sparse  # should detect as sparse

        X_ep, Y_ep, Y_mag = dataset[0]
        assert X_ep.shape[0] <= 20
        assert X_ep.shape[1] == 10
        assert Y_ep.shape[0] == X_ep.shape[0]
        assert Y_mag.shape[0] == X_ep.shape[0]
        assert isinstance(X_ep, torch.Tensor)
        assert isinstance(Y_ep, torch.Tensor)
        assert isinstance(Y_mag, torch.Tensor)

    def test_function_dataset_dense(tmp_path: Path):
        """Test FunctionDataset with dense features (raw format)."""
        # Create dummy inputs
        inputs = np.random.rand(100, 10).astype(np.float32)
        
        # Create dummy h5 file with dense activations
        features_path = tmp_path / "features_dense.h5"
        dense_data = np.random.rand(100, 8).astype(np.float32)  # all non-zero
        
        with h5py.File(features_path, 'w') as f:
            for i in range(100):
                f.create_dataset(str(i), data=dense_data[i])

        dataset = FunctionDataset(
            inputs=inputs,
            features_path=features_path,
            seq_len=20,
            epoch_size=50,
            min_nonzero=1
        )

        assert len(dataset) == 50
        assert dataset.feature_dim == 10
        assert dataset.num_functions == 8
        assert not dataset.is_sparse  # should detect as dense

        X_ep, Y_ep, Y_mag = dataset[0]
        assert X_ep.shape[0] <= 20
        assert X_ep.shape[1] == 10
        assert Y_ep.shape[0] == X_ep.shape[0]
        assert Y_mag.shape[0] == X_ep.shape[0]
        assert isinstance(X_ep, torch.Tensor)
        assert isinstance(Y_ep, torch.Tensor)
        assert isinstance(Y_mag, torch.Tensor)

    def test_load_backbone_standard_format(tmp_path: Path):
        """Test loading backbone representations with standard 'representations' key."""
        backbone_path = tmp_path / "backbone_reps.h5"
        dummy_reps = np.random.rand(50, 768).astype(np.float32)
        
        with h5py.File(backbone_path, 'w') as f:
            f.create_dataset('representations', data=dummy_reps, compression='gzip')
        
        loaded_reps = load_backbone(str(backbone_path))
        
        assert np.array_equal(loaded_reps, dummy_reps)
        assert loaded_reps.shape == (50, 768)
        assert loaded_reps.dtype == np.float32

    def test_load_backbone_sae_raw_format(tmp_path: Path):
        """Test loading backbone representations with SAE raw format (numeric keys)."""
        backbone_path = tmp_path / "backbone_reps_raw.h5"
        dummy_reps = np.random.rand(3, 768).astype(np.float32)
        
        with h5py.File(backbone_path, 'w') as f:
            for i in range(3):
                f.create_dataset(str(i), data=dummy_reps[i])
        
        loaded_reps = load_backbone(str(backbone_path))

        assert np.array_equal(loaded_reps, dummy_reps)
        assert loaded_reps.shape == (3, 768)
        assert loaded_reps.dtype == np.float32

    def test_function_dataset_subsample_dims(tmp_path: Path):
        """Exact-count, seed-reproducible task-dimension subsampling."""
        inputs = np.random.rand(100, 10).astype(np.float32)
        features_path = tmp_path / "features_40.h5"
        dense = np.random.rand(100, 40).astype(np.float32)
        with h5py.File(features_path, 'w') as f:
            for i in range(100): f.create_dataset(str(i), data=dense[i])

        ds    = FunctionDataset(inputs=inputs, features_path=features_path, seq_len=20, epoch_size=50, min_nonzero=1, n_task_dims=12, dim_seed=0)
        same  = FunctionDataset(inputs=inputs, features_path=features_path, seq_len=20, epoch_size=50, min_nonzero=1, n_task_dims=12, dim_seed=0)
        other = FunctionDataset(inputs=inputs, features_path=features_path, seq_len=20, epoch_size=50, min_nonzero=1, n_task_dims=12, dim_seed=1)
        assert len(ds.train_dims) == 12
        assert ds.train_dims == same.train_dims
        assert ds.train_dims != other.train_dims

    def test_count_removed_latents(tmp_path: Path):
        """Count columns dropped by the min_nonzero filter, per feature file."""
        sparse_fp = tmp_path / "sparse_counts.h5"
        with h5py.File(sparse_fp, 'w') as f:
            for i in range(3):
                g = f.create_group(str(i))
                g.create_dataset("activations", data=[1.0, 2.0])
                g.create_dataset("indices", data=[0, i + 1])   # col 0 hits every image; cols 1,2,3 once each

        removed, total = count_removed_latents(sparse_fp, min_nonzero=2)
        print(f"{sparse_fp.name}: removed {removed} / {total} columns (min_nonzero=2)")
        assert (total, removed) == (4, 3)

        dense_fp = tmp_path / "dense_counts.h5"
        dense = np.array([[1, 0, 3, 4], [5, 0, 7, 8], [9, 0, 11, 0]], dtype=np.float32)
        with h5py.File(dense_fp, 'w') as f:
            for i in range(3): f.create_dataset(str(i), data=dense[i])

        removed, total = count_removed_latents(dense_fp, min_nonzero=3)
        print(f"{dense_fp.name}: removed {removed} / {total} columns (min_nonzero=3)")
        assert (total, removed) == (4, 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        things_root = setup_things_root(tmp_path)
        test_things_dataset(things_root)
        test_things_dataset_with_custom_transform(things_root)
        test_things_dataset_no_transform(things_root)
        
        original_coco_train_images = NUM_COCO_TRAIN_IMAGES
        NUM_COCO_TRAIN_IMAGES = 2
        test_coco_dataset(tmp_path)
        NUM_COCO_TRAIN_IMAGES = original_coco_train_images
        
        test_image_dataset(tmp_path)
        test_test_transform()
        test_h5_to_np_sparse_format(tmp_path)
        test_h5_to_np_dense_format(tmp_path)
        test_h5_to_np_dense_format_with_filtering(tmp_path)
        test_function_dataset_sparse(tmp_path)
        test_function_dataset_dense(tmp_path)
        test_function_dataset_subsample_dims(tmp_path)
        test_count_removed_latents(tmp_path)
        test_load_backbone_standard_format(tmp_path)
        test_load_backbone_sae_raw_format(tmp_path)

