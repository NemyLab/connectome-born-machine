import itertools

import numpy as np

from cbm.iqp import IQPModel, estimate, exact_correlators, exact_distribution, train


def small_model(n=8, n_visible=8, seed=0):
    rng = np.random.default_rng(seed)
    gates = [(i,) for i in range(n)] + [p for p in itertools.combinations(range(n), 2) if rng.random() < 0.5]
    return IQPModel(n, n_visible, gates), rng.normal(scale=0.4, size=len(gates))


def test_monte_carlo_correlators_match_exact_statevector():
    model, theta = small_model()
    p = exact_distribution(model, theta)
    assert np.isclose(p.sum(), 1)
    sets = [(0,), (3,), (0, 1), (2, 5), (1, 4, 6), (0, 2, 3, 7), (1, 2, 3, 4, 5)]
    est = estimate(model, theta.astype(np.float32), sets, n_x=200000, seed=1)
    assert np.abs(est - exact_correlators(p, sets, 8)).max() < 0.01


def test_hidden_qubits_are_marginalised():
    model, theta = small_model(n=9, n_visible=6, seed=3)
    p = exact_distribution(model, theta)
    sets = [(0, 1), (2, 5), (0, 3, 4, 5)]
    est = estimate(model, theta.astype(np.float32), sets, n_x=200000, seed=2)
    assert np.abs(est - exact_correlators(p, sets, 9)).max() < 0.01


def test_training_recovers_pair_correlators_of_a_teacher():
    model, theta_true = small_model(n=6, seed=5)
    p = exact_distribution(model, theta_true)
    sets = [(i,) for i in range(6)] + list(itertools.combinations(range(6), 2))
    target = exact_correlators(p, sets, 6)
    theta, _ = train(model, sets, target, steps=1500, batch=64, n_x=256, lr=0.05, verbose=False)
    fit = exact_correlators(exact_distribution(model, theta), sets, 6)
    assert np.sqrt(np.mean((fit - target) ** 2)) < 0.03
