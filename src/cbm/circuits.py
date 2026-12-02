"""Qiskit circuits for trained IQP models (visible qubits only: one- and two-qubit X-type gates).

The model state is prod_j exp(i theta_j X_{g_j}) |0...0>. With X = H Z H this is
H^n . prod exp(i theta Z..) . H^n, and exp(i a Z) = RZ(-2a), exp(i a ZZ) = RZZ(-2a) up to a phase.
Measured bit 1 = region active (spin -1)."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


def iqp_circuit(theta: np.ndarray, Theta: np.ndarray, measure=True, tol=1e-9) -> QuantumCircuit:
    n = len(theta)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if abs(Theta[i, j]) > tol:
                qc.rzz(-2.0 * float(Theta[i, j]), i, j)
    for i in range(n):
        qc.rz(-2.0 * float(theta[i]), i)
    qc.h(range(n))
    if measure:
        qc.measure_all()
    return qc


def counts_to_spins(counts: dict, n: int) -> np.ndarray:
    """Bitstring counts (Qiskit order: qubit 0 is the rightmost character) to a (shots, n) array of +/-1."""
    rows = []
    for b, c in counts.items():
        s = 1 - 2 * np.array([int(ch) for ch in b.replace(" ", "")[::-1][:n]], dtype=np.int8)
        rows.append(np.repeat(s[None, :], c, axis=0))
    return np.concatenate(rows)
