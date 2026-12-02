"""Loading the packed EBRAINS data (200 HCP subjects, Schaefer 100) and basic statistics.

Spins: +1 = region below its run mean, -1 = above (the Z eigenvalue of the
measured bit, with bit 1 = "active"). All even-order statistics are unaffected
by this sign convention.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
N_REGIONS = 100
T_PER_SUBJECT = 4800

# fixed split of the 200 subjects (permutation with seed 2026)
_perm = np.random.default_rng(2026).permutation(200)
PILOT = np.sort(_perm[:20])       # used only to choose settings
TRAIN = np.sort(_perm[20:140])    # 120 subjects
TEST = np.sort(_perm[140:])       # 60 subjects


def load_spins(subject_idx=None, gsr=False) -> np.ndarray:
    """(n_subjects, 4800, 100) int8 array of +/-1.

    gsr=True reads the series from which the global signal (mean over the 100
    regions, per run) was regressed out before z-scoring and binarising.
    """
    d = np.load(DATA / ("connectome_pack_gsr.npz" if gsr else "connectome_pack.npz"), allow_pickle=False)
    bits = d["bold_bits"] if subject_idx is None else d["bold_bits"][subject_idx]
    b = np.unpackbits(bits, axis=1)[:, :T_PER_SUBJECT * N_REGIONS]
    return (1 - 2 * b.astype(np.int8)).reshape(len(bits), T_PER_SUBJECT, N_REGIONS)


def load_structural():
    d = np.load(DATA / "structural_pack.npz", allow_pickle=False)
    counts = d["counts"].astype(np.float64).copy()
    lengths = d["lengths"].astype(np.float64)
    for k in range(len(counts)):
        np.fill_diagonal(counts[k], 0.0)
    return counts, lengths


def pair_moments(spins: np.ndarray):
    """Means and pair correlators pooled over subjects and time."""
    x = spins.reshape(-1, spins.shape[-1])
    m = np.zeros(x.shape[1]); c = np.zeros((x.shape[1], x.shape[1]))
    for i in range(0, len(x), 100000):
        blk = x[i:i + 100000].astype(np.float32)
        m += blk.sum(0); c += blk.T @ blk
    return m / len(x), c / len(x)


def set_correlators_per_subject(spins: np.ndarray, sets: np.ndarray) -> np.ndarray:
    """<prod of spins over each set>, per subject. sets: (n_sets, order). Returns (n_subjects, n_sets)."""
    out = np.zeros((spins.shape[0], len(sets)))
    for s in range(spins.shape[0]):
        x = spins[s]
        p = x[:, sets[:, 0]].copy()
        for k in range(1, sets.shape[1]):
            p *= x[:, sets[:, k]]
        out[s] = p.mean(0, dtype=np.float64)
    return out


def set_correlators(samples: np.ndarray, sets: np.ndarray, chunk=20000) -> np.ndarray:
    """Same for a flat (n_samples, n) array of +/-1 samples."""
    acc = np.zeros(len(sets)); n = 0
    for i in range(0, len(samples), chunk):
        x = samples[i:i + chunk]
        p = x[:, sets[:, 0]].astype(np.int8).copy()
        for k in range(1, sets.shape[1]):
            p *= x[:, sets[:, k]]
        acc += p.sum(0, dtype=np.float64); n += len(x)
    return acc / n


def random_sets(order: int, n_sets: int, seed: int, n=N_REGIONS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([np.sort(rng.choice(n, order, replace=False)) for _ in range(n_sets)])
