"""Fast classical training of IQP circuits with one- and two-qubit gates.

Parameterisation: visible qubits 0..n-1 with one-qubit angles theta (n,),
visible-visible pair angles Theta (n, n; symmetric, zero diagonal, restricted
to a mask), and H hidden qubits coupled to visible qubits by W (n, H; masked).
One-qubit gates on hidden qubits and hidden-hidden gates do not affect the
visible marginal and are omitted.

With x a uniformly random +/-1 vector over all qubits and

    A_i(x) = theta_i + sum_k Theta_ik x_k + sum_h W_ih x_h ,

the expectation of the Z-parity on a visible set a is

    <Z_a> = E_x prod_{i in a} cos(2 B_i),   B_i = A_i - sum_{j in a, j != i} Theta_ij x_j ,

because gates inside a overlap it twice and drop out, and averaging over
x_a turns cos(2 sum_i x_i B_i) into the product. For pairs this gives the
whole matrix from a few matrix products (C = cos 2A, S = sin 2A, T = 2 Theta):

    M_ij = cos^2 T_ij E[C_i C_j] + cos T_ij sin T_ij (E[x_i C_i S_j] + E[x_j S_i C_j])
           + sin^2 T_ij E[x_i x_j S_i S_j].

Note: with no visible-visible gates the model is a classical mixture of 2^H
product distributions (given the hidden x_h the visible qubits are independent
with <Z_i> = cos 2(theta_i + sum_h W_ih x_h)); it can be sampled without a
quantum computer.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _sym(P, mask):
    return 0.5 * (P + P.T) * mask


def _moments(theta, Th, W, xv, xh):
    A = theta[None, :] + xv @ Th
    if W.shape[1]:
        A = A + xh @ W.T
    C = jnp.cos(2 * A); S = jnp.sin(2 * A)
    n_x = xv.shape[0]
    cT = jnp.cos(2 * Th); sT = jnp.sin(2 * Th)
    xC = xv * C; xS = xv * S
    CC = C.T @ C / n_x
    X1 = xC.T @ S / n_x                      # E[x_i C_i S_j]
    SS = xS.T @ xS / n_x
    M = cT * cT * CC + cT * sT * (X1 + X1.T) + sT * sT * SS
    return C.mean(0), M


_moments_jit = jax.jit(_moments)


def moments(params, n_x=200000, seed=0, chunk=4000):
    """Monte Carlo estimate of the means (n,) and pair matrix (n, n) of the visible qubits."""
    theta, Th, W = [jnp.asarray(p, jnp.float32) for p in params]
    n, H = W.shape
    key = jax.random.PRNGKey(seed)
    m = np.zeros(n); M = np.zeros((n, n)); reps = int(np.ceil(n_x / chunk))
    for _ in range(reps):
        key, k1, k2 = jax.random.split(key, 3)
        xv = jax.random.rademacher(k1, (chunk, n), dtype=jnp.float32)
        xh = jax.random.rademacher(k2, (chunk, max(H, 1)), dtype=jnp.float32)[:, :H]
        a, b = _moments_jit(theta, Th, W, xv, xh)
        m += np.asarray(a, np.float64); M += np.asarray(b, np.float64)
    M /= reps; np.fill_diagonal(M, 1.0)
    return m / reps, M


@jax.jit
def _set_corr(theta, Th, W, xv, xh, sets):
    A = theta[None, :] + xv @ Th + xh @ W.T
    k = sets.shape[1]
    prod = 1.0
    for p in range(k):
        B = A[:, sets[:, p]]
        for q in range(k):
            if q != p:
                B = B - Th[sets[:, p], sets[:, q]][None, :] * xv[:, sets[:, q]]
        prod = prod * jnp.cos(2 * B)
    return prod.mean(0)


def set_correlators(params, sets, n_x=200000, seed=1, chunk=2000):
    """<Z_a> for an (n_sets, k) integer array of visible sets."""
    theta, Th, W = [jnp.asarray(p, jnp.float32) for p in params]
    n, H = W.shape
    if H == 0:
        W = jnp.zeros((n, 1), jnp.float32); H = 1
    sets = jnp.asarray(np.asarray(sets), jnp.int32)
    key = jax.random.PRNGKey(seed)
    out = np.zeros(sets.shape[0]); reps = int(np.ceil(n_x / chunk))
    for _ in range(reps):
        key, k1, k2 = jax.random.split(key, 3)
        xv = jax.random.rademacher(k1, (chunk, n), dtype=jnp.float32)
        xh = jax.random.rademacher(k2, (chunk, H), dtype=jnp.float32)
        out += np.asarray(_set_corr(theta, Th, W, xv, xh, sets), np.float64)
    return out / reps


def fit(mean, corr, mask_vv, mask_vh, *, steps=3000, n_x=1024, lr=0.02, seed=0,
        init_scale=0.1, init_theta=np.pi / 4, w_mean=5.0, init=None):
    """Fit angles to target means (n,) and pair correlations (n, n).

    Loss: unbiased estimate of the mean squared error over the pairs, plus
    w_mean times that over the means, from two independent Monte Carlo batches.
    Returns (theta, Theta, W) as numpy arrays and the training-loss trace.
    """
    n = len(mean); H = mask_vh.shape[1]
    rng = np.random.default_rng(seed)
    mvv = jnp.asarray(np.asarray(mask_vv, bool) & ~np.eye(n, dtype=bool), jnp.float32)
    mvh = jnp.asarray(mask_vh, jnp.float32).reshape(n, H)
    tm = jnp.asarray(mean, jnp.float32); tc = jnp.asarray(corr, jnp.float32)
    off = jnp.asarray(~np.eye(n, dtype=bool), jnp.float32)
    if init is None:
        params = (jnp.asarray(init_theta + 0.02 * rng.normal(size=n), jnp.float32),
                  jnp.asarray(init_scale * rng.normal(size=(n, n)), jnp.float32),
                  jnp.asarray(init_scale * rng.normal(size=(n, H)), jnp.float32))
    else:
        params = tuple(jnp.asarray(p, jnp.float32) for p in init)

    def loss(params, xv1, xh1, xv2, xh2):
        th, P, Wr = params
        Th = _sym(P, mvv); W = Wr * mvh
        m1, M1 = _moments(th, Th, W, xv1, xh1)
        m2, M2 = _moments(th, Th, W, xv2, xh2)
        lp = jnp.sum((M1 - tc) * (M2 - tc) * off) / jnp.sum(off)
        lm = jnp.mean((m1 - tm) * (m2 - tm))
        return lp + w_mean * lm

    @jax.jit
    def step_fn(params, m, v, key, t, cur_lr):
        ks = jax.random.split(key, 4)
        xv1 = jax.random.rademacher(ks[0], (n_x, n), dtype=jnp.float32)
        xv2 = jax.random.rademacher(ks[1], (n_x, n), dtype=jnp.float32)
        xh1 = jax.random.rademacher(ks[2], (n_x, max(H, 1)), dtype=jnp.float32)[:, :H]
        xh2 = jax.random.rademacher(ks[3], (n_x, max(H, 1)), dtype=jnp.float32)[:, :H]
        val, g = jax.value_and_grad(loss)(params, xv1, xh1, xv2, xh2)
        new_p, new_m, new_v = [], [], []
        for p, gi, mi, vi in zip(params, g, m, v):
            mi = 0.9 * mi + 0.1 * gi; vi = 0.999 * vi + 0.001 * gi * gi
            p = p - cur_lr * (mi / (1 - 0.9 ** t)) / (jnp.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
            new_p.append(p); new_m.append(mi); new_v.append(vi)
        return tuple(new_p), tuple(new_m), tuple(new_v), val

    m = tuple(jnp.zeros_like(p) for p in params); v = tuple(jnp.zeros_like(p) for p in params)
    key = jax.random.PRNGKey(seed + 1000)
    trace = []; run = 0.0
    for t in range(1, steps + 1):
        key, k = jax.random.split(key)
        params, m, v, val = step_fn(params, m, v, k, float(t), lr * (0.05 ** (t / steps)))
        run += float(val)
        if t % 250 == 0:
            trace.append(run / 250); run = 0.0
    th, P, Wr = params
    return (np.asarray(th, np.float64), np.asarray(_sym(P, mvv), np.float64),
            np.asarray(Wr * mvh, np.float64)), trace


def fit_multistart(mean, corr, mask_vv, mask_vh, *, seeds=(0, 1, 2), scales=(0.05, 0.15, 0.3), **kw):
    """Run `fit` from several seeds and initial scales; keep the lowest training error.

    Selection uses the training targets only (pair RMSE plus mean RMSE from a
    large Monte Carlo sample). Returns params, info dict.
    """
    n = len(mean); iu = np.triu_indices(n, 1)
    best = None; table = []
    for sc in scales:
        for sd in seeds:
            params, trace = fit(mean, corr, mask_vv, mask_vh, seed=sd, init_scale=sc, **kw)
            m, M = moments(params, n_x=40000, seed=123)
            e_pair = float(np.sqrt(np.mean((M[iu] - corr[iu]) ** 2)))
            e_mean = float(np.sqrt(np.mean((m - mean) ** 2)))
            table.append((sc, sd, e_pair, e_mean))
            if best is None or e_pair + e_mean < best[0]:
                best = (e_pair + e_mean, params, sc, sd)
    return best[1], dict(scale=best[2], seed=best[3], starts=table)


def to_gates(params, tol=0.0):
    """Gate list for cbm.iqp.IQPModel (visible qubits first, then hidden) and the angle vector."""
    theta, Th, W = params
    n, H = W.shape
    gates = [(i,) for i in range(n)]; ang = list(theta)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(Th[i, j]) > tol:
                gates.append((i, j)); ang.append(Th[i, j])
    for i in range(n):
        for h in range(H):
            if abs(W[i, h]) > tol:
                gates.append((i, n + h)); ang.append(W[i, h])
    return gates, np.array(ang)
