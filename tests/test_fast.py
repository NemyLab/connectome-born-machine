import numpy as np
import pytest
from cbm import fast
from cbm.iqp import IQPModel, exact_distribution, exact_correlators


def _random_params(n, H, seed, density=0.6):
    rng = np.random.default_rng(seed)
    Th = np.triu(rng.normal(scale=0.5, size=(n, n)) * (rng.random((n, n)) < density), 1); Th = Th + Th.T
    W = rng.normal(scale=0.5, size=(n, H)) * (rng.random((n, H)) < 0.8)
    return rng.normal(scale=0.7, size=n), Th, W


@pytest.mark.parametrize("H", [0, 3])
def test_moments_and_sets_match_statevector(H):
    n = 7
    params = _random_params(n, H, seed=H)
    gates, ang = fast.to_gates(params)
    p = exact_distribution(IQPModel(n + H, n, gates), ang)
    singles = [(i,) for i in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    triples = [(0, 1, 2), (1, 3, 6), (2, 4, 5)]
    quads = [(0, 1, 2, 3), (1, 2, 4, 6), (0, 3, 5, 6)]
    m, M = fast.moments(params, n_x=400000, seed=0)
    assert np.abs(m - exact_correlators(p, singles, n + H)).max() < 0.01
    assert np.abs(np.array([M[a] for a in pairs]) - exact_correlators(p, pairs, n + H)).max() < 0.01
    for sets in (pairs, triples, quads):
        est = fast.set_correlators(params, np.array(sets), n_x=400000)
        assert np.abs(est - exact_correlators(p, sets, n + H)).max() < 0.01


def test_fit_recovers_teacher():
    n, H = 8, 2
    rng = np.random.default_rng(5)
    mask = np.triu(rng.random((n, n)) < 0.5, 1); mask = mask | mask.T
    mh = np.ones((n, H), bool)
    teacher = (np.pi / 4 + 0.1 * rng.normal(size=n), 0.3 * rng.normal(size=(n, n)) * mask, 0.3 * rng.normal(size=(n, H)))
    teacher = (teacher[0], np.triu(teacher[1], 1) + np.triu(teacher[1], 1).T, teacher[2])
    m, M = fast.moments(teacher, n_x=400000)
    params, info = fast.fit_multistart(m, M, mask, mh, steps=1500, seeds=(0, 1), scales=(0.15, 0.3))
    m2, M2 = fast.moments(params, n_x=400000, seed=9)
    iu = np.triu_indices(n, 1)
    assert np.sqrt(np.mean((M2[iu] - M[iu]) ** 2)) < 0.02
    assert np.abs(m2 - m).max() < 0.03
