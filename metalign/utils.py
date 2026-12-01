__all__ = ["fix_state_dict", "calc_cka", "calc_class_separation", "calc_within_category_discriminability", "cka_null_draws", "calc_r2", "encode", "fisher_pval", "fdr_bh"]

from pathlib import Path

import numpy as np
import torch
from einops import einsum
from fastcore.script import call_parse
from huggingface_hub import hf_hub_download
from scipy.stats import chi2

from .model import get_model


def fix_state_dict(state_dict: dict) -> dict:
    """
    torch compile seems to add `_orig_mod.` prefix to all module names in state_dict.
    
    this function removes that prefix if it exists.

    taken from [here](https://github.com/karpathy/nanoGPT/blob/eba36e84649f3c6d840a93092cb779a260544d08/train.py#L169-L174)
    """
    unwanted_prefix = '_orig_mod.' 
    for k,_ in list(state_dict.items()): 
        if k.startswith(unwanted_prefix): 
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k) 

    return state_dict

def calc_r2(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """
    calculate r2 for a batch.
    """
    if targets.numel() < 2: return 0.0 # Not enough data for variance
    
    ss_res = torch.sum((targets - preds) ** 2)
    ss_tot = torch.sum((targets - targets.mean()) ** 2)
    
    if ss_tot < 1e-6: return 0.0 # Constant target, R2 undefined/0
        
    return 1.0 - (ss_res / ss_tot).item()

def calc_cka(X:torch.Tensor, Y:torch.Tensor):
    """
    Calculate centered kernel alignment (CKA) between two batched tensors.

    Args:
        X (torch.Tensor): First tensor (batch, observations, features).
        Y (torch.Tensor): Second tensor (batch, observations, features).
    """

    # subtract the mean of each observation
    X = X - X.mean(1, keepdim=True)
    Y = Y - Y.mean(1, keepdim=True)

    # observation-space Gram matrices. linear CKA is identical to the feature-space form
    # (||YᵀX||²_F = <XXᵀ, YYᵀ>, ||XᵀX||_F = ||XXᵀ||_F) but stays feasible for any feature count
    K = einsum(X, X, "b o1 f, b o2 f -> b o1 o2")
    L = einsum(Y, Y, "b o1 f, b o2 f -> b o1 o2")

    top = einsum(K, L, "b o1 o2, b o1 o2 -> b")
    bottom = torch.linalg.matrix_norm(K, ord='fro', dim=(1,2)) * torch.linalg.matrix_norm(L, ord='fro', dim=(1,2))

    return top / bottom


def fisher_pval(pvals):
    "Combine independent p-values via Fisher's method"
    # prevent log(0) if there is
    pvals = np.clip(pvals, 1e-16, 1.0)
    stat = -2 * np.sum(np.log(pvals))
    return chi2.sf(stat, df=2 * len(pvals))

def fdr_bh(pvals_dict):
    "Benjamini-Hochberg FDR correction on a {roi: pval} dict"
    keys = list(pvals_dict.keys())
    p    = np.array([pvals_dict[k] for k in keys])
    n    = len(p)
    order     = np.argsort(p)
    corrected = np.minimum(1, p[order] * n / np.arange(1, n + 1))
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    result    = np.empty(n)
    result[order] = corrected
    return dict(zip(keys, result))

def encode(reps: np.ndarray, tag: str, backbone: str) -> np.ndarray:
    """Encode backbone reps through a trained transformer.

    Args:
        reps (np.ndarray): backbone features (n_images, feat).
        tag (str): checkpoint tag, e.g. main or static_linear.
        backbone (str): backbone key.

    Returns:
        np.ndarray: encoded representations (n_images, feat).
    """
    rel   = f"data/checkpoints/[{tag}]_{backbone}/model.pt"
    local = Path(rel)
    p     = local if local.exists() else hf_hub_download("candemircan/metalign", rel, repo_type="dataset")  # locally-fit baselines first, else HF
    ckpt = torch.load(p, weights_only=False)
    model = get_model(ckpt["config"])
    model.load_state_dict(fix_state_dict(ckpt["state_dict"]))
    model.eval()
    return model.encode(torch.from_numpy(reps)).numpy()

def calc_class_separation(X:torch.Tensor, y:torch.Tensor):
    """
    Calculates class separation metric $R^2 = 1 - \\sigma^2_\\text{within} / \\sigma^2_\\text{total}$,
    where each $\\sigma^2$ is a variance: a sum of squared deviations divided by its observation count.
    See [the original paper](https://arxiv.org/abs/2010.16402), which formulates this with respect
    to pairwise distances.

    Handles both single-label (1D y) and multi-label (2D binary y) cases.

    Args:
        X (torch.Tensor): Input embeddings (observations, features).
        y (torch.Tensor): Class labels (1D long tensor or 2D binary-int tensor).
    """
    
    # the metric is based on cosine distance, which is proportional to squared Euclidean distance on L2-normalized vectors
    X_norm = torch.nn.functional.normalize(X.float(), p=2, dim=1)

    # use the population variance (unbiased=False) to match the paper's formulation as an average of pairwise distances
    sigma_total_sq = X_norm.var(dim=0, unbiased=False).sum()

    if torch.isclose(sigma_total_sq, torch.tensor(0.0)): return 0.0

    within_ss = 0.

    if y.dim() == 1:
        # single-label case (e.g., y = [0, 1, 0, 2, ...])
        classes = torch.unique(y)
        K = len(classes)
        for k in classes:
            X_k = X_norm[y == k]
            within_ss += ((X_k - X_k.mean(0)) ** 2).sum()

    elif y.dim() == 2:
        # multi-label case (e.g., y = [[1, 0], [0, 1], [1, 1], ...])
        K = y.shape[1]
        for k in range(K):
            mask_k = y[:, k].bool()
            if mask_k.sum() > 0: # only count classes with members
                X_k = X_norm[mask_k]
                within_ss += ((X_k - X_k.mean(0)) ** 2).sum()

    else:
        raise ValueError(f"y must be 1D or 2D, but got {y.dim()}D")

    if K == 0: return 0.0

    # within-class SS over the observation count N, so R^2 = 1 - SS_within/SS_total
    sigma_within_sq = within_ss / X_norm.shape[0]

    r_sq = 1.0 - (sigma_within_sq / sigma_total_sq)

    return r_sq.item()

def calc_within_category_discriminability(X:torch.Tensor, fine:torch.Tensor, coarse:torch.Tensor):
    """Mean over categories of the fine-label class separation among the members of each category.

    Args:
        X (torch.Tensor): Input embeddings (observations, features).
        fine (torch.Tensor): Fine labels (observations,).
        coarse (torch.Tensor): Binary category membership (observations, categories).
    """
    scores = [calc_class_separation(X[m], fine[m]) for m in coarse.bool().T if fine[m].unique().numel() > 1]
    return sum(scores) / len(scores) if scores else 0.0

def cka_null_draws(pool:torch.Tensor, n_draws:int, seed:int) -> torch.Tensor:
    """Select draws from a null of spectrum-matched random-projection CKA values, reproducibly.

    Args:
        pool (torch.Tensor): CKA values from the seeded random projections (draws,).
        n_draws (int): Number of draws to select.
        seed (int): RNG seed selecting the draws.
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(pool.numel(), generator=g)[:n_draws]
    return pool[idx]

@call_parse
def main():
    """
    cka tests, adapted from [here](https://github.com/patrickmineault/codebook_examples/blob/main/cka/test_cka_step3.py), also some class separation tests
    """
    # some config
    bs, n_obs, n_feats = 5, 20, 2
    X, Y = torch.rand(bs, n_obs, n_feats), torch.rand(bs, n_obs, n_feats)

    # trivially cka(X,X) should be 1
    assert all(torch.isclose(calc_cka(X, X), torch.ones(bs)))

    # swapping orders of columns should not change this
    X_sw = X.clone()
    X_sw[:, :, [1,0]] = X_sw[:, :, [0,1]]
    assert all(torch.isclose(calc_cka(X, X_sw), torch.ones(bs)))

    # adding a column offset shouldnt change things
    X_coffset = X.clone()
    X_coffset[:, :, [0]] += 10
    assert all(torch.isclose(calc_cka(X, X_coffset), torch.ones(bs)))

    # isotropic scaling shouldnt change cka
    cka1 = calc_cka(X,Y)
    cka2 = calc_cka(X * 23, Y * -2)
    assert all(torch.isclose(cka1,cka2))

    # if scaling isnt isotropic, cka should be different
    cka1 = calc_cka(X,Y)
    Y_noniso = Y.clone()
    Y_noniso[:, :, [0]] *= 4
    cka2 = calc_cka(X, Y_noniso)
    assert not all(torch.isclose(cka1, cka2))

    # rotations shouldnt matter 
    rotation = torch.tensor([[1, -1], [1, 1]],dtype=X.dtype) / torch.sqrt(torch.tensor(2))
    
    # is this actually a pure rotation?
    assert torch.isclose(torch.det(rotation),torch.ones(1))
    assert torch.isclose(torch.linalg.matrix_rank(rotation), torch.tensor(rotation.shape[0]))
    
    X_rot = X @ rotation
    cka1 = calc_cka(X, Y)
    cka2 = calc_cka(X_rot, Y)
    assert all(torch.isclose(cka1,cka2))

    # the observation-space Gram form must equal the feature-space form
    Xc, Yc = X - X.mean(1, keepdim=True), Y - Y.mean(1, keepdim=True)
    top_f = torch.linalg.matrix_norm(einsum(Yc, Xc, "b o f1, b o f2 -> b f1 f2"), ord='fro', dim=(1,2)) ** 2
    bot_f = torch.linalg.matrix_norm(einsum(Xc, Xc, "b o f1, b o f2 -> b f1 f2"), ord='fro', dim=(1,2)) * \
            torch.linalg.matrix_norm(einsum(Yc, Yc, "b o f1, b o f2 -> b f1 f2"), ord='fro', dim=(1,2))
    assert all(torch.isclose(calc_cka(X, Y), top_f / bot_f, atol=1e-5))

    # Test 1: 1D Perfect Separation
    X1 = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    y1 = torch.tensor([0, 0, 1, 1])
    r1 = calc_class_separation(X1, y1)
    assert torch.isclose(torch.tensor(r1), torch.tensor(1.0)), f"Test 1 Failed: {r1}"

    # Test 2: 1D No Separation (Identical Distributions)
    X2 = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    y2 = torch.tensor([0, 0, 1, 1])
    r2 = calc_class_separation(X2, y2)
    assert torch.isclose(torch.tensor(r2), torch.tensor(0.0)), f"Test 2 Failed: {r2}"

    # Test 3: 1D Total Collapse (No variance)
    X3 = torch.tensor([[1., 1.], [1., 1.], [1., 1.], [1., 1.]])
    y3 = torch.tensor([0, 1, 0, 1])
    r3 = calc_class_separation(X3, y3)
    assert torch.isclose(torch.tensor(r3), torch.tensor(0.0)), f"Test 3 Failed: {r3}"

    # Test 4: 1D Single point per class
    X4 = torch.tensor([[1., 0.], [0., 1.]])
    y4 = torch.tensor([0, 1])
    r4 = calc_class_separation(X4, y4)
    assert torch.isclose(torch.tensor(r4), torch.tensor(1.0)), f"Test 4 Failed: {r4}"


    # Test 5: 2D Perfect Separation (equivalent to Test 1)
    X5 = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    y5 = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]])
    r5 = calc_class_separation(X5, y5)
    assert torch.isclose(torch.tensor(r5), torch.tensor(1.0)), f"Test 5 Failed: {r5}"

    # Test 6: 2D No Separation (equivalent to Test 2)
    X6 = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    y6 = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]])
    r6 = calc_class_separation(X6, y6)
    assert torch.isclose(torch.tensor(r6), torch.tensor(0.0)), f"Test 6 Failed: {r6}"

    # Test 7: 2D Total Collapse (equivalent to Test 3)
    X7 = torch.tensor([[1., 1.], [1., 1.], [1., 1.], [1., 1.]])
    y7 = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]])
    r7 = calc_class_separation(X7, y7)
    assert torch.isclose(torch.tensor(r7), torch.tensor(0.0)), f"Test 7 Failed: {r7}"

    # Test 8: 2D Partial Overlap (Reduces separation)
    # X points are perfectly separable, but one point belongs to both classes.
    # This should *reduce* R2 from 1.0, because class 0 is not "pure".
    X8 = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    y8 = torch.tensor([[1, 0], [1, 0], [1, 1], [0, 1]])
    r8 = calc_class_separation(X8, y8)
    assert 0.0 < r8 < 1.0, f"Test 8 Failed: {r8}"

    # Test 9: 2D Edge Cases (Single member, No members)
    X9 = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [2., 2.]])
    # Class 0: 2 members (var=0). Class 1: 1 member (var=0). Class 2: 0 members (var=0).
    y9 = torch.tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
    r9 = calc_class_separation(X9, y9)
    # Total var > 0, but total within-class var is 0.
    assert torch.isclose(torch.tensor(r9), torch.tensor(1.0)), f"Test 9 Failed: {r9}"

    # Test 10: 2D No Classes
    X10 = torch.tensor([[1., 0.], [0., 1.]])
    y10 = torch.empty(2, 0).int() # 2 obs, 0 classes
    r10 = calc_class_separation(X10, y10)
    assert torch.isclose(torch.tensor(r10), torch.tensor(0.0)), f"Test 10 Failed: {r10}"

    # Test 11: unbalanced classes. The within-class term is a sum of squared deviations over the observation count (a variance),
    # so the metric is 1/3 here, not the 5/9 of a sum over classes of within-class variances.
    X11 = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    y11 = torch.tensor([0, 0, 0, 1])
    assert torch.isclose(torch.tensor(calc_class_separation(X11, y11)), torch.tensor(1/3)), calc_class_separation(X11, y11)

    # Within-category discriminability: category A separates its fine labels (1.0), category B does not (0.0) -> 0.5
    Xw = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.], [1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    fine_w = torch.tensor([0,0,1,1, 2,2,3,3])
    coarse_w = torch.tensor([[1,0]]*4 + [[0,1]]*4)
    assert torch.isclose(torch.tensor(calc_within_category_discriminability(Xw, fine_w, coarse_w)), torch.tensor(0.5))

    # CKA null draws: reproducible from a seed, draw count is an argument
    pool = torch.arange(10.)
    d0 = cka_null_draws(pool, 5, seed=0)
    assert torch.equal(d0, cka_null_draws(pool, 5, seed=0))       # same seed -> same draws
    assert torch.equal(cka_null_draws(pool, 3, seed=0), d0[:3])   # draw count is an argument
    assert not torch.equal(d0, cka_null_draws(pool, 5, seed=1))   # seed changes the draws
