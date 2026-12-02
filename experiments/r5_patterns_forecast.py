"""Aim 2 forecast without hardware: pattern statistics of the anatomy circuits (noiseless matrix-product-state
samples) against test data and classical references, 34 areas, events."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

n = 34; sp = spins("reduced", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = te.iu
Xte = sp[data.TEST].reshape(-1, n); Xtr = sp[data.TRAIN].reshape(-1, n)
Wr, _ = structural("reduced")
thr_l, Rl = bl.fit_dichotomised_gaussian_general(tr.mean, tr.corr); Rn = bl.nearest_correlation(Rl)
def stats(S, name, **kw):
    K = (S < 0).sum(1).astype(float); x = S.astype(np.float32); m = x.mean(0); conn = (x.T @ x / len(x) - np.outer(m, m))[iu]
    pk = np.bincount(K.astype(int), minlength=n + 1) / len(K); pt = np.bincount((Xte < 0).sum(1), minlength=n + 1) / len(Xte)
    return dict(model=name, **kw, explained=1 - np.mean((conn - te.conn[iu]) ** 2) / np.mean(te.conn[iu] ** 2), mean_K=K.mean(), var_K=K.var(),
                P_K0=(K == 0).mean(), P_K_ge5=(K >= 5).mean(), P_K_ge8=(K >= 8).mean(), tv_PK=0.5 * np.abs(pk - pt).sum())
rows = [stats(Xte, "test data"), stats(Xtr, "training data"),
        stats(np.where(np.random.default_rng(0).random((400000, n)) < (1 + tr.mean) / 2, 1, -1), "independent areas"),
        stats(bl.sample_dichotomised_gaussian(thr_l, Rn, 400000, seed=1), "thresholded Gaussian, all pairs")]
for cap in (3, 4, 6):
    E = capped_edges(Wr, cap)
    rows.append(stats(bl.sample_dichotomised_gaussian(thr_l, bl.fit_sparse_gaussian(Rn, graphs.adjacency(E, n)), 400000, seed=1), "Gaussian on anatomy", cap=cap))
    for chi in (32, 64):
        rows.append(stats(np.load(CACHE / f"mps_cap{cap}_chi{chi}.npy"), f"circuit (MPS, bond {chi})", cap=cap))
    S = np.load(CACHE / f"mps_cap{cap}_chi64.npy"); rng = np.random.default_rng(1)
    rows.append(stats(np.where(rng.random(S.shape) < 0.02, -S, S), "circuit + 2% bit flips", cap=cap))
t = pd.DataFrame(rows); t.to_csv(ROOT / "results/round4/patterns_forecast.csv", index=False)
pd.set_option("display.width", 200); print(t.round(4).to_string(index=False))
