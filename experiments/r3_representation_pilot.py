"""Comparison of binary representations (appendix A; 20 pilot subjects, data only). Resumable per subject."""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm import data, representations as R

R.deconvolve.__defaults__ = (1.0, 150)
OUT = ROOT / "results/round3/pilot"; OUT.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(str(ROOT / "data/raw/bold_raw_*.npy")))
raw = [np.load(f, mmap_mode="r") for f in files]
triples = data.random_sets(3, 2000, seed=12)
N_SURR = {"deconv": 5}

for s in data.PILOT:
    f = OUT / f"subject_{s:03d}.json"
    if f.exists():
        continue
    t0 = time.time(); rng = np.random.default_rng(1000 + int(s))
    z = [R.preprocess(np.asarray(raw[s // 50][s % 50, r])) for r in range(4)]
    res = {}
    for kind in R.KINDS:
        ns = N_SURR.get(kind, 20)
        b = [R.binarise(zr, kind) for zr in z]
        surr = []
        for k in range(ns):
            surr.append(np.concatenate([R.binarise(R.surrogate(zr, rng), kind) for zr in z]))
        ball = np.concatenate(b)
        k99 = float(np.mean([np.quantile(sb.sum(1), 0.99) for sb in surr]))
        d = R.pattern_stats(ball, triples, k_tail=np.ceil(k99))
        ss = [R.pattern_stats(sb, triples, k_tail=np.ceil(k99)) for sb in surr]
        co1 = R.coactivation(np.concatenate(b[:2])); co2 = R.coactivation(np.concatenate(b[2:]))
        iu = np.triu_indices(100, 1)
        res[kind] = dict(data=d, surr_mean={k: float(np.mean([q[k] for q in ss])) for k in d},
                         surr_sd={k: float(np.std([q[k] for q in ss])) for k in d},
                         retest=float(np.corrcoef(co1[iu], co2[iu])[0, 1]))
        np.save(OUT / f"coact_{kind}_{s:03d}.npy", R.coactivation(ball).astype(np.float32))
    json.dump(res, open(f, "w"))
    print(f"subject {s}: {time.time() - t0:.0f}s", flush=True)
