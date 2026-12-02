"""Distribution over 20 independent placement searches of the share of the data's squared pair correlation
(correlation coefficients, test subjects) that falls on couplers, for every weighting; plus the random-placement null."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

OUT = ROOT / "results/paper"; rows = []; rng = np.random.default_rng(3)
counts, lengths = data.load_structural(); L100 = graphs.mean_lengths(lengths)
for tag, atlas, n in (("ibm_aachen_34", "reduced", 34), ("ibm_berlin_34", "reduced", 34), ("ibm_berlin_100", "full", 100)):
    sp = spins(atlas, 1.5); te = Target(sp, data.TEST, n); iu = te.iu
    t2 = (te.conn / np.sqrt(np.outer(1 - te.mean ** 2, 1 - te.mean ** 2))) ** 2; np.fill_diagonal(t2, 0)
    a = np.load(ROOT / f"results/round7/{tag}_anatomy.npz"); phys = sorted(set(a["layout"].tolist())); idx = {q: k for k, q in enumerate(phys)}
    lat = set()
    for f in ("anatomy", "random_1", "random_2", "random_3"):
        b = np.load(ROOT / f"results/round7/{tag}_{f}.npz"); sb = [idx[int(q)] for q in b["layout"]]
        lat |= {tuple(sorted((sb[i], sb[j]))) for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1)))}
    lat = sorted(lat); la = np.array(lat)
    if atlas == "reduced":
        G = np.stack([(GROUP_OF == g).astype(float) for g in range(len(GROUP_NAMES))], 1); cnt = np.einsum("ig,sij,jh->sgh", G, counts, G)
        for k in range(len(cnt)): np.fill_diagonal(cnt[k], 0)
        cbar = counts.mean(0); num = G.T @ (cbar * np.nan_to_num(L100)) @ G; den = G.T @ cbar @ G
        L = np.where(den > 0, num / np.maximum(den, 1e-12), (G.T @ np.nan_to_num(L100) @ G) / np.outer(G.sum(0), G.sum(0)))
        homot = [(i, j) for i in range(n) for j in range(i + 1, n) if GROUP_NAMES[i][1] == GROUP_NAMES[j][1]]
    else:
        cnt, L = counts, L100; key = lambda l: l.split("_", 2)[2]
        homot = [(i, j) for i in range(n) for j in range(i + 1, n) if key(LABELS[i]) == key(LABELS[j])]
    W = {k: graphs.length_corrected_weights(cnt, L, k) for k in ("raw", "volume", "binned")}
    W["binned"] = np.where(np.isfinite(W["binned"]), W["binned"], W["binned"][np.isfinite(W["binned"])].min())
    W["proximity"] = -L + L.max(); np.fill_diagonal(W["proximity"], 0)
    Wh = W["raw"].copy()
    for i, j in homot: Wh[i, j] = Wh[j, i] = W["raw"].max() * 2
    W["raw + homotopic"] = Wh
    null = []
    for _ in range(100000):
        reg = rng.permutation(n); null.append(t2[reg[la[:, 0]], reg[la[:, 1]]].sum())
    null = np.array(null) / t2[iu].sum()
    rows.append(dict(set=tag, weighting="random placement (100,000)", mean=null.mean(), sd=null.std(), lo=np.quantile(null, 0.025), hi=np.quantile(null, 0.975)))
    for name, w in W.items():
        sh = np.array([sum(t2[i, j] for i, j in graphs.embed_in_lattice(w, lat, n, sweeps=400, seed=200 + s)[1]) for s in range(20)]) / t2[iu].sum()
        rows.append(dict(set=tag, weighting=name, mean=sh.mean(), sd=sh.std(), lo=sh.min(), hi=sh.max(), searches_above_null_97_5=int((sh > np.quantile(null, 0.975)).sum()),
                         mean_percentile_in_null=float(np.mean([(null < x).mean() for x in sh]))))
    pd.DataFrame(rows).to_csv(OUT / "search_distribution.csv", index=False); print(tag, "done", flush=True)
pd.set_option("display.width", 200); print(pd.DataFrame(rows).round(3).to_string(index=False))
