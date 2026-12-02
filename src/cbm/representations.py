"""Binary representations of regional BOLD activity, surrogate data and pattern statistics (round 3).

Input everywhere: one run, array (T, n) of raw parcel signals.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

TR = 0.72


def preprocess(x: np.ndarray, gsr=True) -> np.ndarray:
    """Linear detrend, optional global signal regression, z-score per region."""
    T = x.shape[0]
    D = np.stack([np.ones(T), np.linspace(-1, 1, T)], 1)
    a = x.astype(np.float64)
    a = a - D @ np.linalg.lstsq(D, a, rcond=None)[0]
    if gsr:
        g = a.mean(1, keepdims=True)
        a = a - g @ (g.T @ a) / (g.T @ g).item()
    return (a - a.mean(0)) / a.std(0)


def surrogate(z: np.ndarray, rng) -> np.ndarray:
    """Amplitude-adjusted multivariate phase randomisation: the same random phase is added to every
    region at each frequency (keeps power spectra and cross-spectra, hence the covariance, of a
    stationary linear Gaussian process), then each region is rank-remapped to its own original
    values so that the marginal distributions, and with them all event rates, are unchanged."""
    T, n = z.shape
    F = np.fft.rfft(z, axis=0)
    ph = rng.uniform(0, 2 * np.pi, size=F.shape[0]); ph[0] = 0
    if T % 2 == 0:
        ph[-1] = 0
    s = np.fft.irfft(F * np.exp(1j * ph)[:, None], n=T, axis=0)
    out = np.empty_like(z)
    rank = np.argsort(np.argsort(s, axis=0), axis=0)
    zs = np.sort(z, axis=0)
    for j in range(n):
        out[:, j] = zs[rank[:, j], j]
    return out


def hrf(tr=TR, length=32.0):
    t = np.arange(0, length, tr) + 1e-9
    g = lambda a: np.exp((a - 1) * np.log(t) - t - gammaln(a))
    h = g(6.0) - g(16.0) / 6.0
    return h / np.linalg.norm(h)


_H_CACHE = {}


def _conv_matrix(T):
    if T not in _H_CACHE:
        h = hrf(); H = np.zeros((T, T), np.float32)
        for k, v in enumerate(h):
            H += v * np.eye(T, k=-k, dtype=np.float32)
        L = float(np.linalg.norm(H, 2) ** 2)
        _H_CACHE[T] = (H, L)
    return _H_CACHE[T]


def deconvolve(z: np.ndarray, lam=1.0, n_iter=300) -> np.ndarray:
    """Sparse non-negative deconvolution of the canonical haemodynamic response (spike model, as in
    paradigm free mapping): minimise 0.5 |z - H s|^2 + lam * sum(s), s >= 0, by FISTA.
    Returns s (T, n); s > 0 marks an estimated activation onset."""
    H, L = _conv_matrix(z.shape[0])
    Y = z.astype(np.float32); HtY = H.T @ Y
    S = np.zeros_like(Y); V = S.copy(); t = 1.0
    for _ in range(n_iter):
        S_new = np.maximum(V - (H.T @ (H @ V) - HtY + lam) / L, 0.0)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        V = S_new + ((t - 1) / t_new) * (S_new - S); S, t = S_new, t_new
    return S


def binarise(z: np.ndarray, kind: str) -> np.ndarray:
    """kind: 'z0', 'z1', 'z1.5' (thresholds), 'peak1' (local maxima in time above z = 1),
    'deconv' (onsets from sparse deconvolution). Returns bool (T, n), True = active."""
    if kind.startswith("z"):
        return z > float(kind[1:])
    if kind == "peak1":
        b = np.zeros(z.shape, bool)
        b[1:-1] = (z[1:-1] > 1.0) & (z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:])
        return b
    if kind == "deconv":
        return deconvolve(z) > 1e-4
    raise ValueError(kind)


KINDS = ["z0", "z1", "z1.5", "peak1", "deconv"]


def pattern_stats(b: np.ndarray, triples: np.ndarray, k_tail=None) -> dict:
    """Statistics of binary patterns (rows = volumes) used to compare data with surrogates."""
    x = b.astype(np.float32); p = x.mean(0)
    K = x.sum(1); Kc = K - K.mean(); sd = K.std()
    c = x - p
    t3 = (c[:, triples[:, 0]] * c[:, triples[:, 1]] * c[:, triples[:, 2]]).mean(0)
    out = dict(rate=float(p.mean()), k_var=float(sd ** 2), k_skew=float((Kc ** 3).mean() / sd ** 3),
               k_kurt=float((Kc ** 4).mean() / sd ** 4 - 3.0), triple_mean=float(t3.mean()),
               triple_rms=float(np.sqrt((t3 ** 2).mean())))
    if k_tail is not None:
        out["k_tail"] = float((K >= k_tail).mean())
    return out


def coactivation(b: np.ndarray) -> np.ndarray:
    """Covariance of the binary activity (connected pair co-activation)."""
    x = b.astype(np.float32); c = x - x.mean(0)
    return (c.T @ c) / len(c)
