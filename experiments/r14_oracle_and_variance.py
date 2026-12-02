"""Two checks for the manuscript (classical): (1) ceiling of any placement on a patch: regions placed using the
functional data themselves (training subjects), which is circular as a model but bounds what a layout can reach;
(2) how much the result of the placement search varies between runs of the annealing."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

OUT = ROOT / "results/paper"; rows = []
counts, lengths = data.load_structural(); L100 = graphs.mean_lengths(lengths)
for tag, atlas, n in (("ibm_aachen_34", "reduced", 34), ("ibm_berlin_34", "reduced", 34), ("ibm_berlin_100", "full", 100)):
    sp = spins(atlas, 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = tr.iu
    cc = lambda t: t.conn / np.sqrt(np.outer(1 - t.mean ** 2, 1 - t.mean ** 2))
    c2 = cc(tr) ** 2; np.fill_diagonal(c2, 0); t2 = cc(te) ** 2; np.fill_diagonal(t2, 0)
    a = np.load(ROOT / f"results/round7/{tag}_anatomy.npz"); phys = sorted(set(a["layout"].tolist())); idx = {q: k for k, q in enumerate(phys)}
    lat = set()
    for f in ("anatomy", "random_1", "random_2", "random_3"):
        b = np.load(ROOT / f"results/round7/{tag}_{f}.npz"); sb = [idx[int(q)] for q in b["layout"]]
        lat |= {tuple(sorted((sb[i], sb[j]))) for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1)))}
    lat = sorted(lat)
    share = lambda E, m: sum(m[i, j] for i, j in E) / m[iu].sum()
    emb = max((graphs.embed_in_lattice(c2, lat, n, sweeps=600, seed=s) for s in range(8)), key=lambda r: sum(c2[i, j] for i, j in r[1]))
    P, _ = fit_family(tr, emb[1], "direct"); s = score(predict_iqp(P, te), te)
    rows.append(dict(set=tag, what="placement by the functional data (ceiling)", share_on_couplers_test=share(emb[1], t2), explained_pred=s["pair_explained"]))
    W, _ = structural(atlas)
    if atlas == "reduced":
        G = np.stack([(GROUP_OF == g).astype(float) for g in range(len(GROUP_NAMES))], 1); cbar = counts.mean(0)
        num = G.T @ (cbar * np.nan_to_num(L100)) @ G; den = G.T @ cbar @ G
        L = np.where(den > 0, num / np.maximum(den, 1e-12), (G.T @ np.nan_to_num(L100) @ G) / np.outer(G.sum(0), G.sum(0)))
    else:
        L = L100
    prox = -L + L.max(); np.fill_diagonal(prox, 0)
    for name, w in (("streamline count", W), ("proximity", prox)):
        sh = [share(graphs.embed_in_lattice(w, lat, n, sweeps=400, seed=100 + s)[1], t2) for s in range(20)]
        rows.append(dict(set=tag, what=f"{name}: 20 independent searches", share_on_couplers_test=float(np.mean(sh)), sd=float(np.std(sh)), lo=float(np.min(sh)), hi=float(np.max(sh))))
    pd.DataFrame(rows).to_csv(OUT / "oracle_and_search_variance.csv", index=False); print(tag, "done", flush=True)
pd.set_option("display.width", 200); print(pd.DataFrame(rows).round(3).to_string(index=False))
