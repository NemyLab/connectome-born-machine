"""Confirmation analysis of the binary representation (appendix A). Usage: r3_confirmation.py <part> <n_parts>. Resumable per subject."""
import glob, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cbm import data, representations as R

part, n_parts = int(sys.argv[1]), int(sys.argv[2])
OUT = ROOT / "results/round3/confirm"; OUT.mkdir(parents=True, exist_ok=True)
raw = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(str(ROOT / "data/raw/bold_raw_*.npy")))]
triples = data.random_sets(3, 2000, seed=12)
NS = 20


def gsr_z(u):
    g = u.mean(1, keepdims=True)
    a = u - g @ (g.T @ u) / (g.T @ g).item()
    return (a - a.mean(0)) / a.std(0), 1 - a.var(0).mean() / u.var(0).mean()


def dvars(u):
    d = np.sqrt((np.diff(u, axis=0) ** 2).mean(1)); return np.concatenate([[np.median(d)], d])


def flags(d):
    f = d >= np.quantile(d, 0.95); f[1:] |= f[:-1].copy(); return f


for s in range(200):
    if s % n_parts != part or (OUT / f"subject_{s:03d}.json").exists():
        continue
    t0 = time.time(); rng = np.random.default_rng(7000 + s); res = {"A": {}, "B": {}}
    x = [np.asarray(raw[s // 50][s % 50, r]) for r in range(4)]
    # --- A: pilot procedure
    z = [R.preprocess(xr) for xr in x]
    surr = [[R.surrogate(zr, rng) for zr in z] for _ in range(NS)]
    for kind in ("z0", "z1", "z1.5"):
        sb = [np.concatenate([R.binarise(q, kind) for q in sr]) for sr in surr]
        k99 = np.ceil(np.mean([np.quantile(b.sum(1), 0.99) for b in sb]))
        d = R.pattern_stats(np.concatenate([R.binarise(zr, kind) for zr in z]), triples, k_tail=k99)
        ss = [R.pattern_stats(b, triples, k_tail=k99) for b in sb]
        res["A"][kind] = dict(data=d, surr={k: float(np.mean([q[k] for q in ss])) for k in d})
    # --- B: surrogates before global signal regression, motion proxy, censoring (z > 1.5)
    u = [R.preprocess(xr, gsr=False) for xr in x]
    thr = 1.5
    zd, gsv = zip(*[gsr_z(ur) for ur in u]); dd = [dvars(ur) for ur in u]; fd = [flags(d) for d in dd]
    Kd = [(q > thr).sum(1) for q in zd]
    S = []
    for _ in range(NS):
        us = [R.surrogate(ur, rng) for ur in u]
        zs = [gsr_z(q)[0] for q in us]; ds = [dvars(q) for q in us]
        S.append(dict(K=[(q > thr).sum(1) for q in zs], d=ds, f=[flags(d) for d in ds], z=zs))
    k99 = np.ceil(np.mean([np.quantile(np.concatenate(q["K"]), 0.99) for q in S]))
    cat = np.concatenate
    tail = lambda K, keep=None: float((cat(K) >= k99).mean() if keep is None else (cat(K)[cat(keep)] >= k99).mean())
    dratio = lambda K, d: float(cat(d)[cat(K) >= k99].mean() / cat(d)[cat(K) < k99].mean()) if (cat(K) >= k99).any() else float("nan")
    keep_d = [~f for f in fd]
    part_d = cat([(q > thr)[k >= k99] for q, k in zip(zd, Kd)]) if (cat(Kd) >= k99).any() else np.zeros((0, 100), bool)
    part_s = cat([cat([(q > thr)[k >= k99] for q, k in zip(sr["z"], sr["K"])]) for sr in S])
    res["B"] = dict(k99=float(k99), tail_data=tail(Kd), tail_surr=float(np.mean([tail(q["K"]) for q in S])),
                    tail_data_cens=tail(Kd, keep_d), tail_surr_cens=float(np.mean([tail(q["K"], [~f for f in q["f"]]) for q in S])),
                    dratio_data=dratio(Kd, dd), dratio_surr=float(np.nanmean([dratio(q["K"], q["d"]) for q in S])),
                    mean_d=float(cat(dd).mean()), gs_var=float(np.mean(gsv)),
                    kvar_ratio=float(cat(Kd).var() / np.mean([cat(q["K"]).var() for q in S])),
                    run_excess=[float((k >= k99).mean() - np.mean([(q["K"][r] >= k99).mean() for q in S])) for r, k in enumerate(Kd)],
                    run_mean_d=[float(d.mean()) for d in dd], n_tail=int(len(part_d)),
                    part_data=part_d.mean(0).tolist() if len(part_d) else None, part_surr=part_s.mean(0).tolist())
    json.dump(res, open(OUT / f"subject_{s:03d}.json", "w"))
    print(f"subject {s}: {time.time() - t0:.0f}s", flush=True)
