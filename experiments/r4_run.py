"""Design of the circuit (appendix C). Usage: r4_run.py <group>; groups: main_z0, main_z1.5, controls, reduced, classical. Resumable."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

GROUP = sys.argv[1]
OUT = ROOT / "results/round4"; OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / f"{GROUP}.csv"
rows = pd.read_csv(CSV).to_dict("records") if CSV.exists() else []
done = {r["model"] for r in rows}
_T = {}
def T(atlas, thr):
    if (atlas, thr) not in _T:
        sp = spins(atlas, thr); n = sp.shape[2]
        _T[(atlas, thr)] = (Target(sp, data.TRAIN, n), Target(sp, data.TEST, n))
    return _T[(atlas, thr)]

def add(name, pred, te, tr, t0, **extra):
    r = dict(model=name, **score(pred, te), train_pair_rmse=float(np.sqrt(np.mean(((pred[1] - np.outer(pred[0], pred[0])) - tr.conn)[tr.iu] ** 2))),
             seconds=round(time.time() - t0), **extra)
    rows.append(r); done.add(name); pd.DataFrame(rows).to_csv(CSV, index=False)
    print(f"{name:52s} explained {r['pair_explained']:.3f} pair {r['pair_rmse']:.4f} o3 {r['order3_rmse']:.4f} o4 {r['order4_rmse']:.4f} [{r['seconds']}s]", flush=True)

def circuit(name, atlas, thr, edges, family, n_global=0, **extra):
    if name in done: return
    tr, te = T(atlas, thr); t0 = time.time()
    P, which = fit_family(tr, edges, family, n_global)
    mvv, mvh = layout(tr.n, edges, family, n_global)
    add(name, predict_iqp(P, te), te, tr, t0, atlas=atlas, thr=thr, family=family, edges=len(edges), n_global=n_global,
        vv_gates=int(np.triu(mvv, 1).sum()), vh_gates=int(mvh.sum()), qubits=tr.n + mvh.shape[1], start=which, **extra)

W, L = structural("full"); Wr, _ = structural("reduced")
DENS = {"3%": 150, "5%": 248, "10%": 495}
if GROUP.startswith("main_"):
    thr = float(GROUP.split("_z")[1])
    for d, k in DENS.items():
        for fam in ("direct", "ancilla", "both"):
            circuit(f"z>{thr} {fam} {d}", "full", thr, graphs.top_edges(W, k), fam, density=d)
    E = graphs.top_edges(W, 248)
    circuit(f"z>{thr} global hidden 4 only", "full", thr, [], "direct", 4, density="0%")
    circuit(f"z>{thr} direct 5% + 4 global", "full", thr, E, "direct", 4, density="5%")
    circuit(f"z>{thr} both 5% + 4 global", "full", thr, E, "both", 4, density="5%")
elif GROUP == "controls":
    E = graphs.top_edges(W, 248)
    G = [("anatomy", E)] + [(f"rewired {s}", graphs.rewire(E, seed=s)) for s in range(1, 11)] + [(f"length-matched {s}", graphs.length_matched(E, L, seed=s)) for s in range(1, 11)]
    for gname, edges in G:
        circuit(f"z>1.5 direct 5% | {gname}", "full", 1.5, edges, "direct", graph=gname)
    for gname, edges in G:
        circuit(f"z>0.0 ancilla 5% | {gname}", "full", 0.0, edges, "ancilla", graph=gname)
elif GROUP == "reduced":
    for thr in (0.0, 1.5):
        for cap in (3, 4, 6):
            for fam in ("direct", "ancilla", "both"):
                circuit(f"reduced z>{thr} {fam} degree<={cap}", "reduced", thr, capped_edges(Wr, cap), fam, density=f"cap{cap}")
elif GROUP == "classical":
    for atlas, WW in (("full", W), ("reduced", Wr)):
        for thr in (0.0, 1.5):
            tr, te = T(atlas, thr); n = tr.n; rng = np.random.default_rng(0)
            tag = f"{atlas} z>{thr}"
            if f"{tag} training data (noise floor)" not in done:
                add(f"{tag} training data (noise floor)", (tr.mean, tr.corr, tr.c3, tr.c4), te, tr, time.time(), atlas=atlas, thr=thr)
                S = np.where(rng.random((400000, n)) < (1 + tr.mean) / 2, 1, -1).astype(np.int8)
                add(f"{tag} independent regions", predict_samples(S, te), te, tr, time.time(), atlas=atlas, thr=thr)
            thr_l, Rl = bl.fit_dichotomised_gaussian_general(tr.mean, tr.corr)
            graphs_ = [("all pairs", None)] + ([(f"anatomy {d}", graphs.top_edges(WW, k)) for d, k in DENS.items()] if atlas == "full"
                                               else [(f"anatomy degree<={c}", capped_edges(WW, c)) for c in (3, 4, 6)])
            for gname, E in graphs_:
                name = f"{tag} thresholded Gaussian, {gname}"
                if name in done: continue
                t0 = time.time()
                Rg = bl.nearest_correlation(Rl) if E is None else bl.fit_sparse_gaussian(bl.nearest_correlation(Rl), graphs.adjacency(E, n))
                add(name, predict_samples(bl.sample_dichotomised_gaussian(thr_l, Rg, 1000000, seed=1), te), te, tr, t0, atlas=atlas, thr=thr)
