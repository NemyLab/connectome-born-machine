import numpy as np
from qiskit.quantum_info import Statevector
from cbm import fast
from cbm.circuits import iqp_circuit
from cbm.iqp import IQPModel, exact_distribution


def test_circuit_matches_model_distribution():
    rng = np.random.default_rng(3); n = 6
    Th = np.triu(rng.normal(scale=0.5, size=(n, n)), 1); Th = Th + Th.T
    theta = rng.normal(scale=0.7, size=n)
    gates, ang = fast.to_gates((theta, Th, np.zeros((n, 0))))
    p_model = exact_distribution(IQPModel(n, n, gates), ang)
    p_circ = Statevector(iqp_circuit(theta, Th, measure=False)).probabilities()
    assert np.abs(p_model - p_circ).max() < 1e-10
