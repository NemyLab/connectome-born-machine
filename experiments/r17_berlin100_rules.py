"""Circuits for the hardware run on layout rules at 100 regions (ibm_berlin).
Same patch of qubits and couplers as the main 100-region run. Each layout is the best of five annealing runs."""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

tag, n = "ibm_berlin_100", 100; R7 = ROOT / "results/round7"; OUT = ROOT / "results/round17"; OUT.mkdir(exist_ok=True)
counts, lengths = data.load_structural(); L = graphs.mean_lengths(lengths)
key = lambda l: l.split("_", 2)[2]; homot = [(i, j) for i in range(n) for j in range(i + 1, n) if key(LABELS[i]) == key(LABELS[j])]
W = {k: graphs.length_corrected_weights(counts, L, k) for k in ("raw", "binned")}
W["binned"] = np.where(np.isfinite(W["binned"]), W["binned"], W["binned"][np.isfinite(W["binned"])].min())
W["proximity"] = -L + L.max(); np.fill_diagonal(W["proximity"], 0)
Wh = W["raw"].copy()
for i, j in homot: Wh[i, j] = Wh[j, i] = W["raw"].max() * 2
W["raw_homotopic"] = Wh
a = np.load(R7 / f"{tag}_anatomy.npz"); phys = sorted(set(a["layout"].tolist())); idx = {q: k for k, q in enumerate(phys)}
lat = set()
for f in ("anatomy", "random_1", "random_2", "random_3"):
    b = np.load(R7 / f"{tag}_{f}.npz")
    lat |= {tuple(sorted((idx[int(b["layout"][i])], idx[int(b["layout"][j])]))) for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1)))}
lat = sorted(lat); assert len(lat) == 150
sp = spins("full", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = te.iu
cc = lambda m, c: (c / np.sqrt(np.outer(1 - m ** 2, 1 - m ** 2)))[iu]; tt = cc(te.mean, te.conn)
PLAN = [("raw", 10), ("raw", 20), ("raw", 30), ("proximity", 0), ("proximity", 10), ("proximity", 20), ("proximity", 30), ("binned", 0), ("raw_homotopic", 0)]
f_csv = OUT / f"{tag}.csv"; rows = pd.read_csv(f_csv).to_dict("records") if f_csv.exists() else []
for rule, s0 in PLAN:
    slug = f"{rule}_s{s0}"
    if any(r["circuit"] == slug for r in rows): continue
    w = W[rule]; emb = max((graphs.embed_in_lattice(w, lat, n, sweeps=400, seed=s) for s in range(s0, s0 + 5)), key=lambda r: sum(w[i, j] for i, j in r[1]))
    E = emb[1]; P, _ = fit_family(tr, E, "direct"); m, M = fast.moments(P, n_x=400000, seed=5); conn = M - np.outer(m, m)
    np.savez(OUT / f"{tag}_{slug}.npz", theta=P[0], Theta=P[1], layout=np.array([phys[k] for k in emb[0]]), pred_mean=m, pred_conn=conn)
    np.savez(ROOT / f"hardware/predictions/rules_{tag}_{slug}.npz", mean=m, conn=conn)
    rows.append(dict(circuit=slug, rule=rule, seeds=f"{s0}-{s0 + 4}", couplers=len(E), homotopic_on_couplers=int(sum(1 for e in E if e in set(homot))),
                     explained_pred=float(1 - np.sum((cc(m, conn) - tt) ** 2) / np.sum(tt ** 2))))
    pd.DataFrame(rows).to_csv(f_csv, index=False); print(rows[-1], flush=True)
