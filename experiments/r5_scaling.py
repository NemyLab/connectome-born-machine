"""Scaling check (no hardware): 100-region circuits with direct gates on events.
Gate counts after routing, and whether a matrix-product-state simulator still samples them correctly
(the pair correlations it should produce are known from the classical formula)."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *
from cbm.circuits import iqp_circuit, counts_to_spins
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

MODE = sys.argv[1]; n = 100; W, L = structural("full"); OUT = ROOT / "results/round4"
graphs_ = {"top 3% (150)": graphs.top_edges(W, 150), "top 5% (248)": graphs.top_edges(W, 248),
           "at most 3 per region": capped_edges(W, 3), "at most 4 per region": capped_edges(W, 4)}
if MODE == "gates":
    lat = graphs.square_lattice_edges(12, 10)
    maps = {"square 12x10": CouplingMap([list(e) for e in lat] + [list(e[::-1]) for e in lat]), "heavy-hex (115 qubits)": CouplingMap.from_heavy_hex(7)}
    rows = []
    for g, E in graphs_.items():
        qc = QuantumCircuit(n); qc.h(range(n))
        for u, v in E: qc.rzz(0.3, u, v)
        qc.rx(0.3, range(n))
        for mname, cm in maps.items():
            best = None
            for seed in range(5):
                t = transpile(qc, coupling_map=cm, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=seed)
                k = t.count_ops().get("cz", 0); d = t.depth(lambda q: q.operation.num_qubits == 2)
                if best is None or k < best[0]: best = (k, d)
            rows.append(dict(graph=g, pair_gates=len(E), lattice=mname, cz=best[0], cz_depth=best[1])); print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "scaling_gates.csv", index=False)
else:
    sp = spins("full", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = te.iu
    g = MODE; E = graphs_[g]
    fa = OUT / f"angles_full_events_direct_{g.split(' (')[0].replace(' ', '_').replace('%', 'pc')}.npz"
    if fa.exists():
        a = np.load(fa); P = (a["theta"], a["Theta"], np.zeros((n, 0)))
    else:
        P, _ = fit_family(tr, E, "direct"); np.savez(fa, theta=P[0], Theta=P[1])
    m, M = fast.moments(P, n_x=400000, seed=5); pred = (M - np.outer(m, m))[iu]
    print(g, "explained on test (formula): %.3f" % (1 - np.mean((pred - te.conn[iu]) ** 2) / np.mean(te.conn[iu] ** 2)), flush=True)
    on = graphs.adjacency(E)[iu]
    for chi in (16, 64, 256):
        sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=chi)
        t0 = time.time(); res = sim.run(iqp_circuit(P[0], P[1]), shots=20000, seed_simulator=1).result()   # no transpile: Aer caps its coupling map at 63 qubits
        S = counts_to_spins(res.get_counts(), n).astype(np.float32); ms = S.mean(0); conn = (S.T @ S / len(S) - np.outer(ms, ms))[iu]
        print(f"   bond {chi}: {time.time() - t0:.0f}s | pair correlations vs formula: corr {np.corrcoef(conn, pred)[0, 1]:.3f}, on the gated pairs corr {np.corrcoef(conn[on], pred[on])[0, 1]:.3f}, "
              f"RMSE {np.sqrt(np.mean((conn - pred) ** 2)):.4f} (shot noise alone about {np.sqrt(np.mean((1 - ms[iu[0]] ** 2) * (1 - ms[iu[1]] ** 2)) / 20000):.4f}) | mean error {np.abs(ms - m).max():.3f}", flush=True)
