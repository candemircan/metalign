__all__ = ["gp_values", "gp_class_values", "GP_GAMMAS", "GP_NOISES", "gp_choice_nll", "fit_slope", "SoftmaxTempModel", "softmax_cv_trial_metrics"]

import numpy as np
from einops import rearrange
from fastcore.script import call_parse
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.model_selection import StratifiedKFold


def gp_values(x: np.ndarray, r: np.ndarray, gammas: np.ndarray, noises: np.ndarray, scale: float, sq: bool = False, mean: float = 50.) -> np.ndarray:
    """Value of each option as the posterior mean of a Gaussian process on the past options, with kernel exp(-gamma d) (or exp(-gamma d^2)).

    mean + k_*^T (K + noise I)^-1 (r - mean), eq. 2.25 of Rasmussen & Williams 2006 (https://gaussianprocess.org/gpml/),
    with `noise` the ratio of the noise variance to the signal variance. Equal to `mean` on the first trial.

    x (np.ndarray): option features (trial, option, feature)
    r (np.ndarray): option rewards (trial, option)
    gammas (np.ndarray): kernel gradients (gamma,)
    noises (np.ndarray): noise-to-signal variance ratios (noise,)
    scale (float): divisor of the Euclidean distance
    sq (bool): use squared distance
    mean (float): prior mean
    Returns np.ndarray: values (gamma, noise, trial, option); trial t uses only trials < t
    """
    n, o, _ = x.shape
    xf, y = rearrange(x, 't o f -> (t o) f'), rearrange(r, 't o -> (t o)') - mean
    d = cdist(xf, xf) / scale
    k = np.exp(-gammas[:, None, None] * (d ** 2 if sq else d)[None])                       # (gamma, item, item)
    v = np.full((len(gammas), len(noises), n, o), mean)
    for t in range(1, n):  # the set of past items grows with the trial, so the solve cannot be shared across trials
        p = t * o
        # one decomposition serves every noise level. QR iteration, because the divide-and-conquer driver of np.linalg.eigh
        # fails to converge for reps with many identical rows (the nearest-concept control)
        e, u = map(np.stack, zip(*[eigh(kg[:p, :p], driver='ev') for kg in k]))
        proj = np.einsum('gqj,gqi->gji', u, k[:, :p, p:p + o]) * np.einsum('gqj,q->gj', u, y[:p])[:, :, None]
        v[:, :, t] += np.einsum('gji,gnj->gni', proj, 1 / (e[:, None] + noises[None, :, None]))
    return v

def gp_class_values(x: np.ndarray, y: np.ndarray, gammas: np.ndarray, amps: np.ndarray, scale: float, tol: float = 1e-8) -> np.ndarray:
    """Latent posterior mean of a Gaussian-process classifier at each input, given the past inputs, with kernel amp * exp(-gamma d) and a logistic likelihood.

    Laplace approximation of Rasmussen & Williams 2006 (https://gaussianprocess.org/gpml/): the mode f of the latent posterior is found
    by Newton's method (Algorithm 3.1), and the value is k_*^T (y - sigmoid(f)) (eq. 3.21). Zero on the first trial.

    x (np.ndarray): inputs (trial, feature)
    y (np.ndarray): binary labels (trial,)
    gammas (np.ndarray): kernel gradients (gamma,)
    amps (np.ndarray): signal variances (amp,)
    scale (float): divisor of the Euclidean distance
    tol (float): largest Newton step, in y - sigmoid(f), at which the iteration stops
    Returns np.ndarray: decision variable for class 1 (gamma, amp, trial); trial t uses only trials < t
    """
    n, mv = len(x), lambda m, u: (m @ u[..., None])[..., 0]
    k = amps[None, :, None, None] * np.exp(-gammas[:, None, None, None] * (cdist(x, x) / scale))  # (gamma, amp, item, item)
    v, a = np.zeros((len(gammas), len(amps), n)), np.zeros((len(gammas), len(amps), 0))
    for t in range(1, n):
        kt, yt = k[:, :, :t, :t], y[:t]
        def psi(a):  # log posterior of f = K a up to a constant, eq. 3.12
            f = mv(kt, a)
            return -.5 * (a * f).sum(-1) - np.logaddexp(0, -(2 * yt - 1) * f).sum(-1)
        a = np.concatenate([a, np.zeros(a.shape[:2] + (1,))], -1)  # start at the mode of the previous trial
        for _ in range(100):
            f = mv(kt, a)
            pi = expit(f)
            sw = np.sqrt(pi * (1 - pi))
            b = sw ** 2 * f + yt - pi
            da = b - sw * np.linalg.solve(np.eye(t) + sw[..., None] * kt * sw[..., None, :], (sw * mv(kt, b))[..., None])[..., 0] - a
            if np.abs(da).max() < tol: break
            # a full Newton step can overshoot for a large signal variance; psi is concave, so a shorter step raises it
            step, obj = np.ones(a.shape[:2] + (1,)), psi(a)
            while (bad := psi(a + step * da) < obj - 1e-10 * (1 + np.abs(obj))).any(): step[bad] /= 2
            a = a + step * da
        assert np.abs(da).max() < tol, f"Newton's method did not converge at trial {t}: largest step {np.abs(da).max():.2e}"
        v[:, :, t] = mv(k[:, :, t:t + 1, :t], a)[..., 0]
    return v

GP_GAMMAS, GP_NOISES = np.geomspace(0.01, 1000, 26), np.logspace(-3, 3, 13)  # grids of the kernel gradient and of the noise ratio of the GP learner

def gp_choice_nll(v: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Per-trial NLL of the choices at the (gamma, noise) pair with the lowest summed NLL, each pair with its own maximum-likelihood slope.

    v (np.ndarray): decision variable of the GP learner (gamma, noise, trial)
    c (np.ndarray): binary choices (trial,)
    Returns np.ndarray: per-trial NLL (trial,)
    """
    nll = np.stack([fit_slope(u, c)[1] for u in rearrange(v, 'g n t -> (g n) t')])
    return nll[nll.sum(1).argmin()]

def fit_slope(v: np.ndarray, c: np.ndarray) -> tuple:
    """Maximum-likelihood fit of p(c = 1) = sigmoid(beta * v), with beta >= 0.

    v (np.ndarray): decision variable (trial,)
    c (np.ndarray): binary choices (trial,)
    Returns tuple: beta (float), per-trial NLL (trial,)
    """
    rms = np.sqrt(np.mean(v ** 2)) or 1.
    z = (2 * c - 1) * v / rms  # unit scale keeps the optimiser well conditioned; beta is rescaled below
    # -log sigmoid(beta * z) = log(1 + exp(-beta * z)), which stays finite for any slope
    b = minimize(lambda q: (np.logaddexp(0, -q[0] * z).sum(), [-(z * expit(-q[0] * z)).sum()]), [1.], jac=True, method='L-BFGS-B', bounds=[(0, None)]).x[0]
    return b / rms, np.logaddexp(0, -b * z)

class SoftmaxTempModel:
    "Softmax model with temperature and optional position biases."
    def __init__(self, temp_init=1.0, bias_init=0.0):
        self.temp_init, self.bias_init = temp_init, bias_init
        self.temp = temp_init
        self.biases = None

    def _nll(self, params, X, y):
        log_temp = params[0]
        temp = np.exp(log_temp)
        
        # only use biases if they were provided (for 3-choice tasks)
        if len(params) > 1:
            # specifically for 3-choice tasks in odd-one-out
            biases = np.array([params[1], 0.0, params[2]])
            probs = softmax((X + biases) / temp, axis=1)
        else:
            probs = softmax(X / temp, axis=1)

        eps = 1e-15
        probs = np.clip(probs, eps, 1 - eps)
        return -np.mean(np.log(probs[np.arange(len(y)), y]))

    def fit(self, X, y):
        n_choices = X.shape[1]
        if n_choices == 3:
            # use biases for 3-choice tasks (odd-one-out)
            x0 = [np.log(self.temp_init), self.bias_init, self.bias_init]
            bounds = [(-4.6, 4.6), (-10, 10), (-10, 10)]
        else:
            # no biases for other tasks
            x0 = [np.log(self.temp_init)]
            bounds = [(-4.6, 4.6)]

        res = minimize(self._nll, x0, args=(X, y), method='L-BFGS-B', bounds=bounds)
        self.temp = np.exp(res.x[0])
        if n_choices == 3:
            self.biases = np.array([res.x[1], 0.0, res.x[2]])
        return self

    def predict_proba(self, X):
        if self.biases is not None:
            return softmax((X + self.biases) / self.temp, axis=1)
        return softmax(X / self.temp, axis=1)

    def nll(self, X, y):
        probs = self.predict_proba(X)
        eps = 1e-15
        probs = np.clip(probs, eps, 1 - eps)
        return -np.mean(np.log(probs[np.arange(len(y)), y]))


def softmax_cv_trial_metrics(X, y, n_folds=5):
    classes, counts = np.unique(y, return_counts=True)
    n_classes = len(classes)
    if n_classes < 2 or counts.min() < 2: return None, None
    n_folds = min(n_folds, counts.min())
    if n_folds < 2: return None, None

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1234)
    trial_nlls = np.full(len(y), np.nan)
    trial_correct = np.full(len(y), np.nan)

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        if len(np.unique(y_train)) < 2: continue

        model = SoftmaxTempModel().fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        eps = 1e-15
        probs = np.clip(probs, eps, 1 - eps)

        trial_nlls[test_idx] = -np.log(probs[np.arange(len(y_test)), y_test])
        trial_correct[test_idx] = (probs.argmax(axis=1) == y_test).astype(float)

    return trial_nlls, trial_correct


@call_parse
def main():
    n_trials, n_feats, n_opts = 60, 512, 2
    x_rew = np.random.randn(n_trials, n_opts, n_feats)
    y_rew = np.random.rand(n_trials, n_opts)
    t = 7
    x_late = x_rew.copy(); x_late[t:] += 1; y_late = y_rew.copy(); y_late[t:] += 1
    g_ex, x_ex = np.geomspace(0.1, 50, 16), x_rew / np.sqrt(n_feats)
    q_ex, _ = np.linalg.qr(np.random.randn(n_feats, n_feats))
    # GP values: prior mean on the first trial, match a direct solve, use only trials < t, invariant to rotation and translation
    noises = np.logspace(-3, 3, 5)
    for sq in (False, True):
        gv = gp_values(x_ex, y_rew, g_ex, noises, 1., sq)
        assert gv.shape == (len(g_ex), len(noises), n_trials, n_opts) and np.all(gv[:, :, 0] == 50) and np.all(np.isfinite(gv))
        xp = x_ex[:t].reshape(-1, n_feats)
        kern = lambda a, b: np.exp(-g_ex[3] * np.linalg.norm(a[:, None] - b[None], axis=-1) ** (2 if sq else 1))
        assert np.isclose(gv[3, 2, t, 1], 50 + kern(x_ex[t, 1][None], xp)[0] @ np.linalg.solve(kern(xp, xp) + noises[2] * np.eye(len(xp)), y_rew[:t].ravel() - 50))
        assert np.allclose(gp_values(x_late / np.sqrt(n_feats), y_late, g_ex, noises, 1., sq)[:, :, :t], gv[:, :, :t])
        assert np.allclose(gp_values(x_ex @ q_ex + 3, y_rew, g_ex, noises, 1., sq), gv)
    gn = gp_choice_nll(gv[:2, :2, :, 1] - gv[:2, :2, :, 0], np.arange(n_trials) % 2)
    assert gn.shape == (n_trials,) and np.isclose(gn.sum(), min(fit_slope(u, np.arange(n_trials) % 2)[1].sum() for u in (gv[:2, :2, :, 1] - gv[:2, :2, :, 0]).reshape(4, -1)))

    # GP classifier: zero on the first trial, matches scikit-learn's Laplace classifier (Matern with nu = 0.5 is the exponential kernel), uses only trials < t,
    # invariant to rotation and translation, antisymmetric in the labels, and a summed-similarity rule for a small signal variance
    gammas, amps = np.geomspace(0.1, 50, 16), np.logspace(-3, 3, 5)
    x_cat, y_cat = np.random.randn(n_trials, n_feats) / np.sqrt(n_feats), np.array([0, 0, 1] + list(np.random.randint(0, 2, n_trials - 3)))
    cv = gp_class_values(x_cat, y_cat, gammas, amps, 1.)
    assert cv.shape == (len(gammas), len(amps), n_trials) and np.all(cv[:, :, 0] == 0) and np.all(np.isfinite(cv))
    ref = GaussianProcessClassifier(ConstantKernel(amps[3], "fixed") * Matern(1 / gammas[3], "fixed", nu=.5), optimizer=None).fit(x_cat[:t], y_cat[:t]).base_estimator_
    assert np.isclose(cv[3, 3, t], (ref.kernel_(x_cat[t][None], x_cat[:t]) @ (ref.y_train_ - ref.pi_))[0], atol=1e-6)
    x_cl, y_cl = x_cat.copy(), y_cat.copy(); x_cl[t:] += 1; y_cl[t:] = 1 - y_cl[t:]
    assert np.allclose(gp_class_values(x_cl, y_cl, gammas, amps, 1.)[:, :, :t], cv[:, :, :t])
    assert np.allclose(gp_class_values(x_cat @ q_ex + 3, y_cat, gammas, amps, 1.), cv)
    assert np.allclose(gp_class_values(x_cat, 1 - y_cat, gammas, amps, 1.), -cv)
    assert np.isclose(cv[3, 0, t], amps[0] * np.exp(-gammas[3] * np.linalg.norm(x_cat[:t] - x_cat[t], axis=1)) @ (y_cat[:t] - .5), rtol=1e-2)

    rng = np.random.default_rng(0)
    v = rng.standard_normal(20000)
    # fit_slope recovers a known slope; NLL is invariant to the scale of v, and is n log 2 for a constant-zero v
    c = (rng.random(20000) < expit(2. * v)).astype(int)
    b, nll = fit_slope(v, c)
    assert np.isclose(b, 2., atol=.1) and nll.shape == (20000,) and np.all(np.isfinite(nll))
    b10, nll10 = fit_slope(10 * v, c)
    assert np.isclose(b10, b / 10, rtol=1e-3) and np.isclose(nll10.sum(), nll.sum(), rtol=1e-6)
    assert np.isclose(fit_slope(np.zeros(100), np.arange(100) % 4 == 0)[1].sum(), 100 * np.log(2))
    assert fit_slope(-v, c)[0] == 0
