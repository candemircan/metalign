import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastcore.script import call_parse
from joblib import Parallel, delayed, parallel_config
from scipy.spatial.distance import pdist

from metalign.cognitive_model import (
    GP_GAMMAS,
    GP_NOISES,
    gp_choice_nll,
    gp_class_values,
)
from metalign.data import Things, load_backbone
from metalign.model import get_model
from metalign.utils import fix_state_dict

_ = torch.set_grad_enabled(False)
warnings.filterwarnings('ignore')

def _load_model_reps(ckpt_path, backbone_reps):
    "Load model and extract representations via model.encode()"
    ckpt = torch.load(ckpt_path, weights_only=False)
    model = get_model(ckpt['config'])
    model.load_state_dict(fix_state_dict(ckpt['state_dict']))
    model.eval()
    x = backbone_reps if isinstance(backbone_reps, torch.Tensor) else torch.from_numpy(backbone_reps)
    return model.encode(x)


def _learning_setup(experiment_name, backbone_name):
    """Reps, human data, image indices and kernel distance units for the two learning tasks.

    Returns:
        reps (dict): base, meta (the experiment model) and, for a setup other than main, main reps of the THINGS images, each (image, feature)
        dfs (dict): human trials of the reward and category tasks
        idx (dict): THINGS image index of every trial, reward (trial, option) and category (trial,)
        scale (dict): per rep, the median pairwise Euclidean distance over 2,000 images that appear in neither task
    """
    best_models = json.load(open(Path("data/checkpoints") / "best_models.json"))
    backbone_dict = json.load(open(Path("data/backbone_reps") / "backbones.json"))
    base = load_backbone(f"data/backbone_reps/things_{backbone_dict[backbone_name]}.h5")
    reps = dict(base=base, meta=_load_model_reps(best_models[f"[{experiment_name}]"][backbone_name], base))
    if experiment_name != "main": reps["main"] = _load_model_reps(best_models["[main]"][backbone_name], base)
    reps = {k: (v.numpy() if hasattr(v, "numpy") else v).astype(np.float64) for k, v in reps.items()}

    imgs = {str(x): i for i, x in enumerate(Things().images)}
    dfs = {t: pd.read_csv(f"data/external/{t}_learning.csv") for t in ("reward", "category")}
    loc = lambda df, col: np.array([imgs[f"data/external/THINGS/{o.split('stimuli/')[-1]}"] for o in df[col]])
    idx = dict(reward=np.stack([loc(dfs["reward"], "left_image"), loc(dfs["reward"], "right_image")], axis=1), category=loc(dfs["category"], "image"))
    held = np.setdiff1d(np.arange(len(imgs)), np.concatenate([i.ravel() for i in idx.values()]))
    sub = np.random.default_rng(0).choice(held, 2000, replace=False)
    return reps, dfs, idx, {k: np.median(pdist(v[sub])) for k, v in reps.items()}

def _save_trials(df, reps, nlls, output_file):
    "Write per-trial NLLs, in the trial order of `df`: `nlls` holds one array (trial,) per participant x rep, participants outermost"
    pids, n = df.participant.unique(), len(reps)
    trial_df = pd.concat([pd.DataFrame(dict(participant_id=pid, **{f"{k}_nll": v for k, v in zip(reps, nlls[i * n:(i + 1) * n])})) for i, pid in enumerate(pids)], ignore_index=True)
    trial_df.to_hdf(output_file, key='trials', mode='w')
    print(f"Saved {len(trial_df)} trials to {output_file}")

def _nll(x, y, c, scale):
    """Per-trial NLL of one participant's choices under the GP learner.

    GP classifier with a logistic likelihood (Rasmussen & Williams 2006, section 3.4, https://gaussianprocess.org/gpml/), with the signal variance on the inverse of the noise-ratio grid.

    x (np.ndarray): inputs (trial, feature)
    y (np.ndarray): binary labels (trial,)
    c (np.ndarray): binary choices (trial,)
    scale (float): divisor of the Euclidean distance
    """
    return gp_choice_nll(gp_class_values(x, y, GP_GAMMAS, 1 / GP_NOISES, scale), c)

@call_parse
def main(
    experiment_name: str, # a key of best_models.json without brackets, e.g. main, tefull, midsae
    backbone_name: str, # clip, siglip2, dinov3, or mae
    force: bool = False
):
    "Evaluate how well base vs metalign predict human category learning choices"

    eval_path = Path("data/evals/categorylearning")
    eval_path.mkdir(parents=True, exist_ok=True)
    file_name = f"{experiment_name}_{backbone_name}"
    output_file = eval_path / f"{file_name}_trials.h5"

    if output_file.exists() and not force:
        print(f"Output for {file_name} already exists, use --force to overwrite")
        return

    reps, dfs, idx, scale = _learning_setup(experiment_name, backbone_name)
    df, idx = dfs["category"], idx["category"]
    ms = [(df.participant == pid).values for pid in df.participant.unique()]
    # one BLAS thread per worker, so the workers do not oversubscribe the allocated CPUs
    with parallel_config(backend="loky", inner_max_num_threads=1):
        nlls = Parallel(n_jobs=-1)(delayed(_nll)(v[idx[m]], df.true_category_binary.values[m], df.choice.values[m], scale[k]) for m in ms for k, v in reps.items())
    _save_trials(df, reps, nlls, output_file)
