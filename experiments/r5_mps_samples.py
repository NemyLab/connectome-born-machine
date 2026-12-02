"""Noiseless samples of the 34-qubit anatomy circuits from a matrix-product-state simulator (Qiskit Aer),
at two bond dimensions to check convergence. Saves +/-1 samples to data/round4/ (not tracked)."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r4_common import *
from cbm.circuits import iqp_circuit, counts_to_spins
from qiskit import transpile
from qiskit_aer import AerSimulator

n = 34
for cap in (3, 4, 6):
    a = np.load(ROOT / f"results/round4/angles_reduced_events_direct_cap{cap}_anatomy.npz")
    for chi in (32, 64):
        f = CACHE / f"mps_cap{cap}_chi{chi}.npy"
        if f.exists(): continue
        sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=chi)
        t0 = time.time()
        res = sim.run(transpile(iqp_circuit(a["theta"], a["Theta"]), sim), shots=100000, seed_simulator=1).result()
        np.save(f, counts_to_spins(res.get_counts(), n)); print(cap, chi, f"{time.time() - t0:.0f}s", flush=True)
