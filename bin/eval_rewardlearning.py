import warnings
from pathlib import Path

import torch
from fastcore.script import call_parse
from joblib import Parallel, delayed, parallel_config

from metalign.cognitive_model import GP_GAMMAS, GP_NOISES, gp_choice_nll, gp_values

_ = torch.set_grad_enabled(False)
warnings.filterwarnings('ignore')
from eval_categorylearning import _learning_setup, _save_trials


def _nll(x, r, c, scale):
    """Per-trial NLL of one participant's choices under the GP learner.

    x (np.ndarray): option features (trial, option, feature)
    r (np.ndarray): option rewards (trial, option)
    c (np.ndarray): binary choices (trial,)
    scale (float): divisor of the Euclidean distance
    """
    v = gp_values(x, r, GP_GAMMAS, GP_NOISES, scale)
    return gp_choice_nll(v[..., 1] - v[..., 0], c)

@call_parse
def main(
    experiment_name: str, # a key of best_models.json without brackets, e.g. main, tefull, midsae
    backbone_name: str, # clip, siglip2, dinov3, or mae
    force: bool = False
):
    "Evaluate how well base vs metalign predict human reward learning choices"

    eval_path = Path("data/evals/rewardlearning")
    eval_path.mkdir(parents=True, exist_ok=True)
    file_name = f"{experiment_name}_{backbone_name}"
    output_file = eval_path / f"{file_name}_trials.h5"

    if output_file.exists() and not force:
        print(f"Output for {file_name} already exists, use --force to overwrite")
        return

    reps, dfs, idx, scale = _learning_setup(experiment_name, backbone_name)
    df, idx = dfs["reward"], idx["reward"]
    ms = [(df.participant == pid).values for pid in df.participant.unique()]
    # one BLAS thread per worker, so the workers do not oversubscribe the allocated CPUs
    with parallel_config(backend="loky", inner_max_num_threads=1):
        nlls = Parallel(n_jobs=-1)(delayed(_nll)(v[idx[m]], df[["left_reward", "right_reward"]].values[m], df.choice.values[m], scale[k]) for m in ms for k, v in reps.items())
    _save_trials(df, reps, nlls, output_file)
