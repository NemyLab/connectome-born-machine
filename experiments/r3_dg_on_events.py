"""Check before planning any model comparison on events (z > 1.5): once a thresholded Gaussian is fitted to the
BINARY pair co-activations (as every generative model here is), does anything remain of the excess?
Group level: fit on the 120 training subjects, compare with the 60 test subjects."""
import glob, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cbm import data, representations as R

raw = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(str(ROOT / "data/raw/bold_raw_*.npy")))]
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
def bits(subjects):
    return np.concatenate([R.preprocess(np.asarray(raw[s // 50][s % 50, r])) > THR for s in subjects for r in range(4)])
tr = bits(data.TRAIN); te = bits(data.TEST)
n = 100; iu = np.triu_indices(n, 1)
def moments(b):
    x = b.astype(np.float32); return x.mean(0), (x.T @ x) / len(x)
p, P11 = moments(tr)
# latent correlations by Plackett's identity: P11(rho) = p_i p_j + int_0^rho phi2(t_i, t_j; r) dr
t = norm.isf(p); ti, tj = t[iu[0]], t[iu[1]]
r = np.linspace(-0.995, 0.995, 1991)
dens = np.exp(-(ti[:, None] ** 2 - 2 * r * ti[:, None] * tj[:, None] + tj[:, None] ** 2) / (2 * (1 - r ** 2))) / (2 * np.pi * np.sqrt(1 - r ** 2))
cum = np.concatenate([np.zeros((len(ti), 1)), np.cumsum(0.5 * (dens[:, 1:] + dens[:, :-1]) * np.diff(r), axis=1)], axis=1)
cum = cum - cum[:, [995]]                                   # zero at rho = 0
target = P11[iu] - p[iu[0]] * p[iu[1]]
rho = np.array([np.interp(target[k], cum[k], r) for k in range(len(ti))])
Rl = np.eye(n); Rl[iu] = rho; Rl.T[iu] = rho
w, V = np.linalg.eigh(Rl); print("smallest eigenvalue of the latent correlation matrix: %.4f" % w.min())
Rl = (V * np.clip(w, 1e-6, None)) @ V.T; d = np.sqrt(np.diag(Rl)); Rl = Rl / d[:, None] / d[None, :]
rng = np.random.default_rng(0); Lc = np.linalg.cholesky(Rl)
dg = np.concatenate([(rng.normal(size=(100000, n)) @ Lc.T) > t for _ in range(20)])
# the same Gaussian but with the latent correlation taken from the continuous signal (what the surrogates represent)
def stats(b, k_hi):
    K = b.sum(1).astype(float); c = K - K.mean(); sd = K.std()
    return dict(mean=K.mean(), var=sd ** 2, skew=(c ** 3).mean() / sd ** 3, kurt=(c ** 4).mean() / sd ** 4 - 3, **{f"P(K>={k})": (K >= k).mean() for k in k_hi})
Kte = te.sum(1); k_hi = [int(np.quantile(Kte, q)) for q in (0.95, 0.99, 0.999)]
print("threshold z >", THR, "; tail cut-offs (test 95th, 99th, 99.9th percentile of K):", k_hi)
for name, b in (("test data", te), ("training data", tr), ("thresholded Gaussian fitted to binary pairs", dg)):
    s = stats(b, k_hi); print(f"{name:45s}", {k: round(float(v), 4) for k, v in s.items()})
pk = lambda b: np.bincount(b.sum(1), minlength=n + 1) / len(b)
print("total-variation distance of P(K): train vs test %.4f ; Gaussian vs test %.4f" % (0.5 * np.abs(pk(tr) - pk(te)).sum(), 0.5 * np.abs(pk(dg) - pk(te)).sum()))
_, Pd = moments(dg); _, Pt = moments(te)
print("pair co-activation RMSE vs test: train %.5f ; Gaussian %.5f" % (np.sqrt(((P11 - Pt)[iu] ** 2).mean()), np.sqrt(((Pd - Pt)[iu] ** 2).mean())))
for order, seed in ((3, 12), (4, 11)):
    sets = data.random_sets(order, 2000, seed=seed)
    cm = lambda b: np.prod(np.stack([b[:, sets[:, k]] for k in range(order)]), axis=0).mean(0) if False else np.array([b[:, s_].all(1).mean() for s_ in sets])
    a, c, e = cm(te), cm(tr), cm(dg)
    print(f"joint activation of {order} regions (2,000 random sets): test mean {a.mean():.2e}; RMSE train {np.sqrt(((c - a) ** 2).mean()):.2e}; Gaussian {np.sqrt(((e - a) ** 2).mean()):.2e}; ratio of means Gaussian/test {e.mean() / a.mean():.3f}, train/test {c.mean() / a.mean():.3f}")
