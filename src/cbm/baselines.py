"""Classical generative models of binary activity patterns.

- dichotomised Gaussian: threshold a multivariate normal whose correlations
  are chosen to reproduce the binary pair correlations (Macke et al. 2009);
- pairwise maximum-entropy (Ising) model fitted by pseudo-likelihood, on all
  pairs or on a restricted edge set, sampled with Gibbs sweeps;
- restricted Boltzmann machine (scikit-learn, persistent contrastive divergence).

All samplers return +/-1 arrays of shape (n_samples, n).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numba import njit, prange
from scipy.stats import norm


# ----------------------------------------------------------------------------
# Dichotomised Gaussian
# ----------------------------------------------------------------------------

def fit_dichotomised_gaussian(mean: np.ndarray, corr: np.ndarray):
    """Latent thresholds and correlation matrix. Uses the arcsine law
    (exact for zero thresholds; the means here are within 0.04 of zero)."""
    R = np.sin(0.5 * np.pi * np.clip(corr, -1, 1))
    np.fill_diagonal(R, 1.0)
    w, V = np.linalg.eigh(R)
    R = (V * np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(R))
    R = R / d[:, None] / d[None, :]
    thr = norm.ppf(0.5 * (1 - mean))        # P(spin = +1) = (1 + mean) / 2 = P(latent > thr)
    return thr, R


def sample_dichotomised_gaussian(thr, R, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(R)
    out = np.empty((n_samples, len(thr)), dtype=np.int8)
    for i in range(0, n_samples, 50000):
        z = rng.normal(size=(min(50000, n_samples - i), len(thr))) @ Lc.T
        out[i:i + len(z)] = np.where(z > thr, 1, -1)
    return out


# ----------------------------------------------------------------------------
# Pairwise Ising model by pseudo-likelihood
# ----------------------------------------------------------------------------

def fit_ising_pl(x: np.ndarray, mask: np.ndarray | None = None, steps=1500, batch=20000, lr=0.02,
                 seed=0, verbose=False):
    """Maximise the pseudo-likelihood sum_i log P(s_i | s_-i) of P(s) ~ exp(h.s + 0.5 s.J.s).

    x: (N, n) +/-1 samples. mask: boolean (n, n) of allowed couplings (None = all pairs).
    Returns h (n,), J (n, n) symmetric with zero diagonal.
    """
    n = x.shape[1]
    M = np.ones((n, n), bool) if mask is None else mask.copy()
    np.fill_diagonal(M, False)
    Mj = jnp.asarray(M, dtype=jnp.float32)
    rng = np.random.default_rng(seed)

    def loss(params, xb):
        h, A = params
        J = 0.5 * (A + A.T) * Mj
        field = h[None, :] + xb @ J
        return jnp.mean(jnp.sum(jnp.logaddexp(0.0, -2.0 * xb * field), axis=1))

    grad = jax.jit(jax.value_and_grad(loss))
    params = (jnp.zeros(n), jnp.zeros((n, n)))
    m = [jnp.zeros_like(p) for p in params]; v = [jnp.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        xb = jnp.asarray(x[rng.choice(len(x), batch, replace=False)], dtype=jnp.float32)
        val, g = grad(params, xb)
        cur = lr * (0.1 ** (step / steps))
        new = []
        for k in range(2):
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k]
            new.append(params[k] - cur * (m[k] / (1 - 0.9 ** step)) / (jnp.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8))
        params = tuple(new)
        if verbose and step % 500 == 0:
            print(f"    PL step {step}: {float(val):.4f}", flush=True)
    h, A = params
    J = np.asarray(0.5 * (A + A.T) * Mj, dtype=np.float64)
    return np.asarray(h, dtype=np.float64), J


@njit(parallel=True, cache=True)
def _gibbs(states, h, J, n_sweeps, seeds):
    M, n = states.shape
    for c in prange(M):
        np.random.seed(seeds[c])
        s = states[c]
        for _ in range(n_sweeps):
            for i in range(n):
                f = h[i]
                for j in range(n):
                    f += J[i, j] * s[j]
                s[i] = 1 if np.random.random() < 1.0 / (1.0 + np.exp(-2.0 * f)) else -1
    return states


def sample_ising(h, J, init: np.ndarray, n_sweeps=200, seed=0):
    """Gibbs sampling, one chain per row of `init` (start chains from data patterns)."""
    states = init.astype(np.int8).copy()
    seeds = np.random.default_rng(seed).integers(1, 2 ** 31 - 1, size=len(states))
    return _gibbs(states, h, J, n_sweeps, seeds)


# ----------------------------------------------------------------------------
# Restricted Boltzmann machine
# ----------------------------------------------------------------------------

def fit_rbm(x: np.ndarray, n_hidden=64, n_iter=15, lr=0.01, seed=0):
    from sklearn.neural_network import BernoulliRBM
    rbm = BernoulliRBM(n_components=n_hidden, learning_rate=lr, batch_size=100, n_iter=n_iter,
                       random_state=seed)
    rbm.fit((x < 0).astype(np.float32))          # bit 1 = active = spin -1
    return rbm


def sample_rbm(rbm, init: np.ndarray, n_steps=500):
    v = (init < 0).astype(np.float32)
    for _ in range(n_steps):
        v = rbm.gibbs(v)
    return np.where(v > 0.5, -1, 1).astype(np.int8)


# ----------------------------------------------------------------------------
# Round 2: exact (Boltzmann) learning of the Ising model, sparse Gaussian, tuned RBM
# ----------------------------------------------------------------------------

def fit_ising_boltzmann(mean, corr, mask=None, *, iters=1500, chains=4000, sweeps=2, lr=0.05,
                        seed=0, init=None, verbose=False):
    """Maximum-likelihood pairwise Ising model, P(s) ~ exp(h.s + 0.5 s.J.s), by moment matching.

    Gradient of the log-likelihood = data moments - model moments; the model
    moments come from persistent Gibbs chains. Adam steps with a decaying rate;
    the returned parameters are the average over the last fifth of the run.
    Returns h, J and the final chain states.
    """
    n = len(mean)
    M = np.ones((n, n), bool) if mask is None else np.asarray(mask, bool).copy()
    np.fill_diagonal(M, False)
    rng = np.random.default_rng(seed)
    if init is None:
        h = np.arctanh(np.clip(mean, -0.99, 0.99)); J = np.zeros((n, n))
    else:
        h, J = init[0].copy(), init[1] * M
    states = np.where(rng.random((chains, n)) < 0.5, 1, -1).astype(np.int8)
    mh = np.zeros(n); vh = np.zeros(n); mJ = np.zeros((n, n)); vJ = np.zeros((n, n))
    h_avg = np.zeros(n); J_avg = np.zeros((n, n)); n_avg = 0
    for t in range(1, iters + 1):
        seeds = rng.integers(1, 2 ** 31 - 1, size=chains)
        states = _gibbs(states, h, J, sweeps, seeds)
        x = states.astype(np.float32)
        gm = mean - x.mean(0); gJ = (corr - (x.T @ x) / chains) * M
        cur = lr * (0.05 ** (t / iters))
        mh = 0.9 * mh + 0.1 * gm; vh = 0.999 * vh + 0.001 * gm * gm
        mJ = 0.9 * mJ + 0.1 * gJ; vJ = 0.999 * vJ + 0.001 * gJ * gJ
        h = h + cur * (mh / (1 - 0.9 ** t)) / (np.sqrt(vh / (1 - 0.999 ** t)) + 1e-8)
        J = J + cur * (mJ / (1 - 0.9 ** t)) / (np.sqrt(vJ / (1 - 0.999 ** t)) + 1e-8) * M
        if t > 0.8 * iters:
            h_avg += h; J_avg += J; n_avg += 1
        if verbose and t % 250 == 0:
            print(f"    BL iter {t}: rms pair gradient {np.sqrt((gJ[M] ** 2).mean()):.4f}", flush=True)
    return h_avg / n_avg, J_avg / n_avg, states


def fit_sparse_gaussian(R, mask, n_iter=200, tol=1e-7):
    """Gaussian graphical model with a known graph: the covariance W that agrees with R on the
    diagonal and on the edges of `mask`, with zero precision elsewhere (Hastie, Tibshirani &
    Friedman, Elements of Statistical Learning, Algorithm 17.1)."""
    n = R.shape[0]
    A = np.asarray(mask, bool).copy(); np.fill_diagonal(A, False)
    W = R.copy()
    for _ in range(n_iter):
        W_old = W.copy()
        for j in range(n):
            nb = np.flatnonzero(A[j])
            rest = np.delete(np.arange(n), j)
            beta = np.zeros(n)
            if len(nb):
                beta[nb] = np.linalg.solve(W[np.ix_(nb, nb)], R[nb, j])
            w = W[np.ix_(rest, rest)] @ beta[rest]
            W[rest, j] = w; W[j, rest] = w
        if np.abs(W - W_old).max() < tol:
            break
    return W


def fit_rbm_tuned(x: np.ndarray, n_hidden=64, epochs=30, lr0=0.05, lr1=0.002, batch=100, seed=0):
    """BernoulliRBM (persistent contrastive divergence) with a geometrically decaying learning rate."""
    from sklearn.neural_network import BernoulliRBM
    v = (x < 0).astype(np.float32)
    rbm = BernoulliRBM(n_components=n_hidden, learning_rate=lr0, batch_size=batch, n_iter=1, random_state=seed)
    rng = np.random.default_rng(seed)
    for e in range(epochs):
        rbm.learning_rate = lr0 * (lr1 / lr0) ** (e / max(epochs - 1, 1))
        order = rng.permutation(len(v))
        for i in range(0, len(v), batch):
            rbm.partial_fit(v[order[i:i + batch]])
    return rbm


def fit_dichotomised_gaussian_general(mean, corr):
    """Thresholded Gaussian for any activity rate. mean, corr: spin means and raw pair moments
    (+1 = inactive). Latent correlations by Plackett's identity,
    P(both active) = p_i p_j + integral_0^rho phi2(t_i, t_j; r) dr. Returns thresholds (spin = +1
    when latent > thr, as in sample_dichotomised_gaussian) and the latent correlation matrix."""
    n = len(mean); iu = np.triu_indices(n, 1)
    p = 0.5 * (1 - mean)                                  # P(active)
    t = norm.isf(p); ti, tj = t[iu[0]], t[iu[1]]
    target = 0.25 * (corr - np.outer(mean, mean))[iu]     # covariance of the activity bits
    r = np.linspace(-0.995, 0.995, 1991)
    dens = np.exp(-(ti[:, None] ** 2 - 2 * r * ti[:, None] * tj[:, None] + tj[:, None] ** 2) / (2 * (1 - r ** 2))) / (2 * np.pi * np.sqrt(1 - r ** 2))
    cum = np.concatenate([np.zeros((len(ti), 1)), np.cumsum(0.5 * (dens[:, 1:] + dens[:, :-1]) * np.diff(r), axis=1)], axis=1)
    cum = cum - cum[:, [995]]
    rho = np.array([np.interp(target[k], cum[k], r) for k in range(len(ti))])
    Rl = np.eye(n); Rl[iu] = rho; Rl.T[iu] = rho
    return -t, Rl                                          # active = latent > t  <=>  spin +1 when -latent > -t


def nearest_correlation(Rl):
    w, V = np.linalg.eigh(Rl)
    Rl = (V * np.clip(w, 1e-6, None)) @ V.T; d = np.sqrt(np.diag(Rl))
    return Rl / d[:, None] / d[None, :]
