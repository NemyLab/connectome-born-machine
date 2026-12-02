"""Replication in a second parcellation (Schaefer 200, 17 networks). Classical; no hardware.
Usage: r16_replication200.py proxy | fits"""
import glob, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import ROOT, CACHE, Target, fit_family, predict_iqp, score, np, data, graphs, R, fast

MODE = sys.argv[1]; OUT = ROOT / "results/replication200"; OUT.mkdir(exist_ok=True); n = 200
lab = pd.read_csv(ROOT / "data/schaefer200_17networks_centroids.csv"); LAB = lab["ROI Name"].tolist(); XYZ = lab[["R", "A", "S"]].values.astype(float)

def spins200(thr=1.5):
    f = CACHE / f"spins_s200_{thr}.npy"
    if f.exists(): return np.load(f)
    raw = [np.load(p, mmap_mode="r") for p in sorted(glob.glob(str(ROOT / "data/raw200/bold_raw_*.npy")))]
    out = np.empty((200, 4800, n), np.int8)
    for s in range(200):
        for r in range(4):
            out[s, 1200 * r:1200 * (r + 1)] = np.where(R.preprocess(np.asarray(raw[s // 50][s % 50, r], dtype=np.float64), gsr=True) > thr, -1, 1)
    np.save(f, out); return out

d = np.load(ROOT / "data/structural_pack_200.npz"); counts = d["counts"].astype(np.float64); lengths = d["lengths"].astype(np.float64)
for k in range(len(counts)): np.fill_diagonal(counts[k], 0.0)
L = graphs.mean_lengths(lengths); L = np.where(np.isfinite(L), L, np.nanmax(L)); np.fill_diagonal(L, 0)
key = lambda l: l.split("_", 2)[2]
homot = [(i, j) for i in range(n) for j in range(i + 1, n) if key(LAB[i]) == key(LAB[j])]
D = np.sqrt(((XYZ[:, None] - XYZ[None]) ** 2).sum(-1))
W = {k: graphs.length_corrected_weights(counts, L, k) for k in ("raw", "volume", "binned")}
W["binned"] = np.where(np.isfinite(W["binned"]), W["binned"], W["binned"][np.isfinite(W["binned"])].min())
W["proximity"] = -L + L.max(); np.fill_diagonal(W["proximity"], 0)
W["euclidean"] = -D + D.max(); np.fill_diagonal(W["euclidean"], 0)
Wh = W["raw"].copy()
for i, j in homot: Wh[i, j] = Wh[j, i] = W["raw"].max() * 2
W["raw + homotopic"] = Wh
# square lattice 10 x 20 (370 couplers, at most four neighbours per site)
lat = [(r * 20 + c, r * 20 + c + 1) for r in range(10) for c in range(19)] + [(r * 20 + c, (r + 1) * 20 + c) for r in range(9) for c in range(20)]
la = np.array(lat)
sp = spins200(); te = Target(sp, data.TEST, n); iu = te.iu
t2 = (te.conn / np.sqrt(np.outer(1 - te.mean ** 2, 1 - te.mean ** 2))) ** 2; np.fill_diagonal(t2, 0); tot = t2[iu].sum()
H = np.zeros((n, n), bool)
for i, j in homot: H[i, j] = H[j, i] = True
print("regions", n, "| couplers", len(lat), "| active share %.4f | homotopic pairs %d carry %.3f of squared pair correlation" % ((1 - te.mean.mean()) / 2, len(homot), t2[H].sum() / 2 / tot), flush=True)

if MODE == "proxy":
    rng = np.random.default_rng(3); rows = []
    null = np.array([t2[reg[la[:, 0]], reg[la[:, 1]]].sum() for reg in (rng.permutation(n) for _ in range(100000))]) / tot
    rows.append(dict(weighting="random placement (100,000)", mean=null.mean(), sd=null.std(), lo=np.quantile(null, 0.025), hi=np.quantile(null, 0.975)))
    per = {}
    for name, w in W.items():
        sh = np.array([sum(t2[i, j] for i, j in graphs.embed_in_lattice(w, lat, n, sweeps=400, seed=200 + s)[1]) for s in range(20)]) / tot; per[name] = sh
        rows.append(dict(weighting=name, mean=sh.mean(), sd=sh.std(), lo=sh.min(), hi=sh.max(), searches_above_null_97_5=int((sh > np.quantile(null, 0.975)).sum()), searches_above_null_max=int((sh > null.max()).sum())))
        pd.DataFrame(rows).to_csv(OUT / "search_distribution_200.csv", index=False); print(rows[-1], flush=True)
    pd.DataFrame(per).to_csv(OUT / "search_shares_200.csv", index=False)
    cmp = []
    for a, b in (("raw", "proximity"), ("raw", "euclidean"), ("binned", "proximity"), ("binned", "euclidean"), ("raw + homotopic", "raw"), ("volume", "raw")):
        x, y = per[a], per[b]; diff = x.mean() - y.mean(); se = np.sqrt(x.var(ddof=1) / 20 + y.var(ddof=1) / 20)
        cmp.append(dict(comparison=f"{a} - {b}", difference=diff, lo=diff - 2.02 * se, hi=diff + 2.02 * se))
    pd.DataFrame(cmp).to_csv(OUT / "comparisons_200.csv", index=False); print(pd.DataFrame(cmp).round(4).to_string(index=False))

elif MODE == "fits":
    tr = Target(sp, data.TRAIN, n); rows = []
    jobs = [(name, max((graphs.embed_in_lattice(w, lat, n, sweeps=400, seed=s) for s in range(5)), key=lambda r: sum(w[i, j] for i, j in r[1]))[1]) for name, w in W.items()]
    for s in (1, 2, 3):
        reg = np.random.default_rng(100 + s).permutation(n); jobs.append((f"random_{s}", sorted({tuple(sorted((int(reg[a]), int(reg[b])))) for a, b in lat})))
    for name, E in jobs:
        P, _ = fit_family(tr, E, "direct"); sc = score(predict_iqp(P, te), te)
        m, M = fast.moments(P, n_x=400000, seed=5); pc = ((M - np.outer(m, m)) / np.sqrt(np.outer(1 - m ** 2, 1 - m ** 2)))[iu]; tt = np.sqrt(t2[iu]) * np.sign(te.conn[iu])
        rows.append(dict(placement=name, couplers=len(E), share_on_couplers=float(sum(t2[i, j] for i, j in E) / tot), explained=float(1 - np.sum((pc - tt) ** 2) / np.sum(tt ** 2)), explained_unnormalised=sc["pair_explained"]))
        pd.DataFrame(rows).to_csv(OUT / "iqp_fits_200.csv", index=False); print(rows[-1], flush=True)
