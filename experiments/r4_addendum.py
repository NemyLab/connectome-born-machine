"""Additional analyses of the design of the circuit (appendix C). Usage: r4_addendum.py weights|reduced_controls|gates"""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

MODE = sys.argv[1]; OUT = ROOT / "results/round4"; rows = []
def save(): pd.DataFrame(rows).to_csv(OUT / f"addendum_{MODE}.csv", index=False)
if MODE == "weights":
    counts, lengths = data.load_structural(); L = graphs.mean_lengths(lengths); n = 100
    sp = spins("full", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n)
    thr_l, Rl = bl.fit_dichotomised_gaussian_general(tr.mean, tr.corr); Rn = bl.nearest_correlation(Rl)
    for kind in ("raw", "volume", "binned"):
        E = graphs.top_edges(graphs.length_corrected_weights(counts, L, kind), 248)
        P, _ = fit_family(tr, E, "direct"); s = score(predict_iqp(P, te), te)
        g = score(predict_samples(bl.sample_dichotomised_gaussian(thr_l, bl.fit_sparse_gaussian(Rn, graphs.adjacency(E)), 1000000, seed=1), te), te)
        rows.append(dict(weighting=kind, median_length=float(np.median([L[i, j] for i, j in E])), circuit_explained=s["pair_explained"],
                         circuit_rmse=s["pair_rmse"], gaussian_explained=g["pair_explained"], gaussian_rmse=g["pair_rmse"]))
        print(rows[-1], flush=True); save()
elif MODE == "reduced_controls":
    Wr, _ = structural("reduced"); n = len(GROUP_NAMES)
    sp = spins("reduced", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n)
    for cap in (3, 4, 6):
        E = capped_edges(Wr, cap)
        for gname, edges in [("anatomy", E)] + [(f"rewired {s}", graphs.rewire(E, seed=s, n=n)) for s in range(1, 11)]:
            P, _ = fit_family(tr, edges, "direct"); s = score(predict_iqp(P, te), te)
            rows.append(dict(cap=cap, graph=gname, edges=len(edges), **s)); save()
            print(cap, gname, round(s["pair_explained"], 3), flush=True)
            np.savez(OUT / f"angles_reduced_events_direct_cap{cap}_{gname.replace(' ', '_')}.npz", theta=P[0], Theta=P[1])
elif MODE == "gates":
    from qiskit import QuantumCircuit, transpile
    from qiskit.transpiler import CouplingMap
    Wr, _ = structural("reduced"); n = len(GROUP_NAMES)
    lat = graphs.square_lattice_edges(12, 10)
    maps = {"square 12x10": CouplingMap([list(e) for e in lat] + [list(e[::-1]) for e in lat]), "heavy-hex (distance 7, 115 qubits)": CouplingMap.from_heavy_hex(7)}
    for cap in (3, 4, 6):
        E = capped_edges(Wr, cap); qc = QuantumCircuit(n); qc.h(range(n))
        for u, v in E: qc.rzz(0.3, u, v)
        qc.rx(0.3, range(n))
        for mname, cm in maps.items():
            best = None
            for seed in range(10):
                t = transpile(qc, coupling_map=cm, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=seed)
                k = t.count_ops().get("cz", 0); d = t.depth(lambda g: g.operation.num_qubits == 2)
                if best is None or k < best[0]: best = (k, d)
            rows.append(dict(cap=cap, pair_gates=len(E), lattice=mname, cz=best[0], cz_depth=best[1])); print(rows[-1], flush=True); save()
