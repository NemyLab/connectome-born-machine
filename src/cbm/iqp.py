"""Parameterised IQP circuits as generative models, with classical training.

Circuit: all qubits start in |0>; apply prod_j exp(i theta_j X_{g_j}), where
X_{g_j} is a product of Pauli-X on the qubits of gate j (one or two qubits
here); measure every qubit. Equivalently: Hadamards, a diagonal layer of
Z-rotations (RZ, RZZ), Hadamards.

For any set a of qubits, the expectation of the Z-parity on a is

    <Z_a> = E_x [ cos( 2 * sum_{j in A(a)} theta_j * s_j(x) ) ],

where x is a uniformly random +/-1 vector, s_j(x) is the product of x over the
qubits of gate j, and A(a) are the gates that overlap a on an odd number of
qubits. This is a classical Monte Carlo average, so correlators of the model
can be estimated (and the model trained on them) without a quantum computer,
following Recio-Armengol et al., "Train on classical, deploy on quantum"
(arXiv:2503.02934). Drawing samples from the circuit is the part that needs
the quantum processor.

Qubits beyond the first n_visible are hidden: they are part of the circuit but
never appear in a correlator set.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", False)


@dataclass
class IQPModel:
    n_qubits: int
    n_visible: int
    gates: list[tuple[int, ...]]          # each gate: tuple of 1 or 2 qubit indices

    def __post_init__(self):
        g = np.full((len(self.gates), 2), -1, dtype=np.int32)
        for j, q in enumerate(self.gates):
            g[j, :len(q)] = q
        self.gate_qubits = g
        # gates touching each qubit
        self.by_qubit = [[] for _ in range(self.n_qubits)]
        for j, q in enumerate(self.gates):
            for u in q:
                self.by_qubit[u].append(j)

    def odd_gates(self, a) -> np.ndarray:
        """Indices of gates that overlap the qubit set a on an odd number of qubits."""
        cnt = {}
        for u in a:
            for j in self.by_qubit[u]:
                cnt[j] = cnt.get(j, 0) + 1
        return np.array(sorted(j for j, c in cnt.items() if c % 2 == 1), dtype=np.int32)

    def index_table(self, sets) -> tuple[np.ndarray, np.ndarray]:
        """Padded gate-index table for a list of qubit sets (pad index = n_gates, a zero-angle dummy)."""
        lists = [self.odd_gates(a) for a in sets]
        kmax = max(1, max(len(l) for l in lists))
        idx = np.full((len(lists), kmax), len(self.gates), dtype=np.int32)
        for i, l in enumerate(lists):
            idx[i, :len(l)] = l
        return idx

    def signs(self, x: jnp.ndarray) -> jnp.ndarray:
        """s_j(x) for every gate, with a trailing dummy column. x: (n_x, n_qubits) of +/-1."""
        g = self.gate_qubits
        s = x[:, g[:, 0]]
        two = g[:, 1] >= 0
        s = jnp.where(two[None, :], s * x[:, jnp.maximum(g[:, 1], 0)], s)
        return jnp.concatenate([s, jnp.zeros((x.shape[0], 1), s.dtype)], axis=1)


def correlators(theta, sgn, idx):
    """<Z_a> for each row of idx. theta: (G,), sgn: (n_x, G+1), idx: (n_a, k)."""
    th = jnp.concatenate([theta, jnp.zeros(1, theta.dtype)])
    phase = jnp.einsum("xak,ak->ax", sgn[:, idx], th[idx])
    return jnp.cos(2.0 * phase).mean(axis=1)


def estimate(model: IQPModel, theta, sets, n_x=20000, seed=0, chunk=2000, set_chunk=512):
    """Monte Carlo estimate of <Z_a> for many sets (numpy array out)."""
    idx = model.index_table(sets)
    out = np.zeros(len(sets))
    key = jax.random.PRNGKey(seed)
    f = jax.jit(correlators)
    reps = int(np.ceil(n_x / chunk))
    for r in range(reps):
        key, k = jax.random.split(key)
        x = jax.random.rademacher(k, (chunk, model.n_qubits), dtype=jnp.float32)
        sgn = model.signs(x)
        for i in range(0, len(sets), set_chunk):
            out[i:i + set_chunk] += np.asarray(f(theta, sgn, jnp.asarray(idx[i:i + set_chunk])))
    return out / reps


def train(model: IQPModel, sets, targets, *, steps=3000, batch=1024, n_x=512, lr=0.02,
          seed=0, init_scale=0.05, log_every=500, verbose=True, n_always=0, always_weight=1.0,
          init_singles=None):
    """Fit gate angles so that model correlators on `sets` match `targets`.

    Loss: mean over a mini-batch of sets of (f1 - t)(f2 - t), with f1, f2 two
    independent Monte Carlo estimates, which is an unbiased estimate of the
    squared error. Optimiser: Adam.

    The first `n_always` sets (the single-region means) are included in every
    step as a separate term with weight `always_weight`; without this the 100
    means are swamped by the 4,950 pairs and the fit trades them away.
    """
    idx_all = model.index_table(sets)
    targets = np.asarray(targets, dtype=np.float32)
    rng = np.random.default_rng(seed)
    G = len(model.gates)
    init = init_scale * rng.normal(size=G)
    if init_singles is not None:                      # start one-qubit gates at a chosen angle
        one = model.gate_qubits[:, 1] < 0
        init[one] = init_singles + 0.02 * rng.normal(size=int(one.sum()))
    theta = jnp.asarray(init, dtype=jnp.float32)

    idx_fix = jnp.asarray(idx_all[:n_always]) if n_always else None
    t_fix = jnp.asarray(targets[:n_always]) if n_always else None

    def loss_fn(theta, sgn1, sgn2, idx, t):
        f1 = correlators(theta, sgn1, idx)
        f2 = correlators(theta, sgn2, idx)
        val = jnp.mean((f1 - t) * (f2 - t))
        if n_always:
            g1 = correlators(theta, sgn1, idx_fix)
            g2 = correlators(theta, sgn2, idx_fix)
            val = val + always_weight * jnp.mean((g1 - t_fix) * (g2 - t_fix))
        return val

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    m = jnp.zeros(G); v = jnp.zeros(G)
    b1, b2, eps = 0.9, 0.999, 1e-8
    key = jax.random.PRNGKey(seed)
    history = []
    run = 0.0
    for step in range(1, steps + 1):
        sel = n_always + rng.choice(len(sets) - n_always, size=min(batch, len(sets) - n_always), replace=False)
        key, k1, k2 = jax.random.split(key, 3)
        s1 = model.signs(jax.random.rademacher(k1, (n_x, model.n_qubits), dtype=jnp.float32))
        s2 = model.signs(jax.random.rademacher(k2, (n_x, model.n_qubits), dtype=jnp.float32))
        val, g = grad_fn(theta, s1, s2, jnp.asarray(idx_all[sel]), jnp.asarray(targets[sel]))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        cur_lr = lr * (0.1 ** (step / steps))          # smooth decay to lr / 10
        theta = theta - cur_lr * (m / (1 - b1 ** step)) / (jnp.sqrt(v / (1 - b2 ** step)) + eps)
        run += float(val)
        if step % log_every == 0:
            history.append((step, run / log_every))
            if verbose:
                print(f"    step {step}: loss {run / log_every:.5f}", flush=True)
            run = 0.0
    return np.asarray(theta), history


# ----------------------------------------------------------------------------
# Exact reference for small circuits (tests and small-n validation)
# ----------------------------------------------------------------------------

def exact_distribution(model: IQPModel, theta) -> np.ndarray:
    """Probabilities of all 2**n bitstrings (bit k of the index = qubit k). n <= ~20."""
    n = model.n_qubits
    N = 2 ** n
    idx = np.arange(N)
    z = 1 - 2 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)       # +/-1 in the Hadamard basis
    phase = np.zeros(N)
    for th, q in zip(np.asarray(theta, float), model.gates):
        phase += th * np.prod(z[:, list(q)], axis=1)
    amp = np.exp(1j * phase) / np.sqrt(N)
    a = amp.reshape((2,) * n)
    for ax in range(n):                                              # Walsh-Hadamard transform
        a = (np.take(a, 0, axis=ax) + np.take(a, 1, axis=ax), np.take(a, 0, axis=ax) - np.take(a, 1, axis=ax))
        a = np.stack(a, axis=ax) / np.sqrt(2)
    return np.abs(a.reshape(N)) ** 2


def exact_correlators(p: np.ndarray, sets, n: int) -> np.ndarray:
    idx = np.arange(len(p))
    out = []
    for a in sets:
        par = np.zeros(len(p), dtype=np.int64)
        for u in a:
            par ^= (idx >> u) & 1
        out.append(float((p * (1 - 2 * par)).sum()))
    return np.array(out)
