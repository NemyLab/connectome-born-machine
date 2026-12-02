"""Two-qubit gate counts of candidate circuits after routing to a 12 x 10 square lattice (CZ basis).
Angles do not matter for the count; the layout and routing are Qiskit's (optimisation level 3, best of 5 seeds)."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from r2_common import *

c, l = data.load_structural(); W = graphs.consensus_weights(c)
cmap = CouplingMap([list(e) for e in graphs.square_lattice_edges(12, 10)] + [list(e[::-1]) for e in graphs.square_lattice_edges(12, 10)])
sc = lambda k: graphs.top_edges(W, k)
hub = lambda H: [(i, n + h) for h in range(H) for i in range(n)]
lvv, lvh, _ = lattice_native(W)
lat_edges = [(i, j) for i in range(n) for j in range(i + 1, n) if lvv[i, j]] + [(i, n + h) for i in range(n) for h in range(lvh.shape[1]) if lvh[i, h]]
configs = {"hidden only, H=4": (hub(4), 4), "hidden only, H=8": (hub(8), 8), "hidden only, H=16": (hub(16), 16),
           "SC 10%": (sc(495), 0), "SC 10% + H=4": (sc(495) + hub(4), 4), "SC 10% + H=8": (sc(495) + hub(8), 8),
           "SC 10% + H=16": (sc(495) + hub(16), 16), "SC 20%": (sc(990), 0), "lattice-native": (lat_edges, lvh.shape[1]),
           "all pairs": ([tuple(p) for p in pairs.tolist()], 0)}
rows = []
for name, (edges, H) in configs.items():
    qc = QuantumCircuit(n + H)
    qc.h(range(n + H))
    for u, v in edges: qc.rzz(0.3, u, v)
    qc.rx(0.3, range(n))
    best = None
    for seed in range(5 if len(edges) < 3000 else 1):
        t = transpile(qc, coupling_map=cmap, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=seed)
        k = t.count_ops().get("cz", 0); d = t.depth(lambda g: g.operation.num_qubits == 2)
        if best is None or k < best[0]: best = (k, d)
    rows.append(dict(circuit=name, qubits=n + H, pair_gates=len(edges), cz_after_routing=best[0], cz_depth=best[1]))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/round2/gate_counts.csv", index=False)
