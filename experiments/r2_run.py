"""Second classical check (results/round2).
Usage: r2_run.py <group> ; groups: classical, iqp_main, nulls_alone, nulls_h4, secondary.
Resumable: models already in the group's CSV are skipped."""
import json
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r2_common import *

GROUP = sys.argv[1]
GSR = GROUP != "secondary"
OUT = ROOT / "results/round2"; OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / f"{GROUP}.csv"
rows = pd.read_csv(CSV).to_dict("records") if CSV.exists() else []
done = {r["model"] for r in rows}

tr = targets(data.TRAIN, GSR); te = targets(data.TEST, GSR)
m, C = tr["mean"], tr["corr"]
Xtr = tr["spins"].reshape(-1, n); del te["spins"]
counts, lengths = data.load_structural()
W = graphs.consensus_weights(counts); Lm = graphs.mean_lengths(lengths)
sc10 = graphs.top_edges(W, 495)
NONE = np.zeros((n, n), bool)
rng = np.random.default_rng(0)


def add(family, name, pred, t0, **extra):
    r = dict(family=family, model=name, **{f"test_{k}": v for k, v in score(*pred, te).items()},
             train_pair_rmse=rmse(pred[1][iu], C[iu]), seconds=round(time.time() - t0), **extra)
    rows.append(r); done.add(name)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    print(f"{family:10s} {name:36s} pair {r['test_pair_rmse']:.4f} o3 {r['test_order3_rmse']:.4f} "
          f"o4 {r['test_order4_rmse']:.4f} mean {r['test_mean_rmse']:.4f} [{r['seconds']}s]", flush=True)


def iqp(name, mvv, hk, starts="default", **extra):
    if name in done:
        return
    t0 = time.time(); mvh = hk if isinstance(hk, np.ndarray) else hidden_mask(hk, C)
    kw = dict(steps=3000, n_x=1024, lr=0.02)
    if starts == "default":
        params, info = fast.fit_multistart(m, C, mvv, mvh, seeds=(0, 1), scales=(0.05, 0.15), **kw)
    else:                                   # all pairs: square-root start plus two random starts
        w, V = np.linalg.eigh(C); T0 = 0.5 * (V * np.sqrt(np.clip(w, 0, None))) @ V.T; np.fill_diagonal(T0, 0)
        cands = [fast.fit(m, C, mvv, mvh, steps=3000, n_x=1024, lr=0.01, init=(np.full(n, np.pi / 4), T0, np.zeros((n, 0))))[0]]
        cands += [fast.fit(m, C, mvv, mvh, seed=s, init_scale=0.05, **kw)[0] for s in (0, 1)]
        errs = [rmse(fast.moments(p, 40000, seed=123)[1][iu], C[iu]) for p in cands]
        params = cands[int(np.argmin(errs))]; info = dict(scale=-1, seed=int(np.argmin(errs)), starts=errs)
    np.savez(OUT / f"angles_{GROUP}_{name.replace(' ', '_').replace('%', 'pc').replace('=', '').replace(',', '')}.npz",
             theta=params[0], Theta=params[1], W=params[2])
    add("iqp", name, from_iqp(params), t0, vv_gates=int(np.count_nonzero(np.triu(mvv, 1))), vh_gates=int(mvh.sum()),
        hidden=mvh.shape[1], best_scale=info["scale"], best_seed=info["seed"],
        start_spread=float(np.ptp([s[2] if isinstance(s, tuple) else s for s in info["starts"]])), **extra)


def sampled(family, name, fn, **extra):
    if name in done:
        return
    t0 = time.time(); add(family, name, from_samples(fn()), t0, **extra)


def ising_samples(h, J):
    st = np.where(rng.random((20000, n)) < 0.5, 1, -1).astype(np.int8)
    st = bl.sample_ising(h, J, st, n_sweeps=300, seed=2); out = [st.copy()]
    for k in range(19):
        st = bl.sample_ising(h, J, st, n_sweeps=10, seed=3 + k); out.append(st.copy())
    return np.concatenate(out)


def rbm_samples():
    r = bl.fit_rbm_tuned(Xtr[rng.choice(len(Xtr), 200000, replace=False)], n_hidden=32, epochs=20, lr0=0.05, lr1=0.002)
    v = (rng.random((20000, n)) < 0.5).astype(np.float32); out = []
    for k in range(1200):
        v = r.gibbs(v)
        if k >= 1000 and k % 10 == 0:
            out.append(np.where(v > 0.5, -1, 1).astype(np.int8))
    return np.concatenate(out)


def control_graphs():
    g = [("structural 10%", sc10)]
    g += [(f"rewired {s}", graphs.rewire(sc10, seed=s)) for s in range(1, 11)]
    g += [(f"length-matched {s}", graphs.length_matched(sc10, Lm, seed=s)) for s in range(1, 11)]
    g += [("shortest 495", graphs.shortest_edges(Lm, 495))]
    return g


def classical(full=True):
    thr, R = bl.fit_dichotomised_gaussian(m, C)
    if "training data (noise floor)" not in done:
        add("data", "training data (noise floor)", (m, C, tr["c3"], tr["c4"]), time.time())
        add("classical", "independent regions", from_samples(np.where(rng.random((400000, n)) < (1 + m) / 2, 1, -1).astype(np.int8)), time.time())
    sampled("classical", "dichotomised Gaussian", lambda: bl.sample_dichotomised_gaussian(thr, R, 1000000, seed=1))
    sampled("classical", "Ising, all pairs", lambda: ising_samples(*bl.fit_ising_boltzmann(m, C, iters=1500, chains=4000, lr=0.02)[:2]))
    sampled("classical", "RBM, 32 hidden", rbm_samples)
    if not full:
        return
    sampled("classical", "Ising on structural 10%", lambda: ising_samples(*bl.fit_ising_boltzmann(m, C, mask=graphs.adjacency(sc10), iters=1500, chains=4000, lr=0.02)[:2]))
    Rl = np.sin(0.5 * np.pi * C); np.fill_diagonal(Rl, 1.0)
    for gname, E in control_graphs():
        sampled("gaussian-graph", f"Gaussian on {gname}",
                lambda E=E: bl.sample_dichotomised_gaussian(thr, bl.fit_sparse_gaussian(Rl, graphs.adjacency(E)), 400000, seed=1))


if GROUP == "classical":
    classical()
elif GROUP == "iqp_main":
    for H in (1, 2, 4, 8, 16):
        iqp(f"hidden only, H={H}", NONE, ("global", H))
    for H in (4, 8, 16):
        iqp(f"structural 10% + H={H}", graphs.adjacency(sc10), ("global", H))
    iqp("all pairs", ~np.eye(n, dtype=bool), None, starts="sqrt")
    iqp("structural 20%", graphs.adjacency(graphs.top_edges(W, 990)), None)
    iqp("structural 40%", graphs.adjacency(graphs.top_edges(W, 1980)), None)
    for K in (7, 17):
        iqp(f"module hidden, K={K}", NONE, ("modules", K))
        iqp(f"structural 10% + module hidden, K={K}", graphs.adjacency(sc10), ("modules", K))
    lvv, lvh, _ = lattice_native(W)
    iqp("lattice-native", lvv, lvh)
elif GROUP == "nulls_alone":
    for gname, E in control_graphs():
        iqp(gname, graphs.adjacency(E), None)
elif GROUP == "nulls_h4":
    for gname, E in control_graphs():
        iqp(f"{gname} + H=4", graphs.adjacency(E), ("global", 4))
elif GROUP == "secondary":
    classical(full=False)
    for H in (4, 8, 16):
        iqp(f"hidden only, H={H}", NONE, ("global", H))
    iqp("structural 10%", graphs.adjacency(sc10), None)
    for H in (4, 8):
        iqp(f"structural 10% + H={H}", graphs.adjacency(sc10), ("global", H))
    iqp("all pairs", ~np.eye(n, dtype=bool), None, starts="sqrt")
