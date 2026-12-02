"""Summary of the representation pilot."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm import data, graphs, representations as R

OUT = ROOT / "results/round3/pilot"
subs = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / "subject_*.json")))]
ids = [int(Path(f).stem.split("_")[1]) for f in sorted(glob.glob(str(OUT / "subject_*.json")))]
counts, lengths = data.load_structural(); W = graphs.consensus_weights(counts); L = graphs.mean_lengths(lengths)
iu = np.triu_indices(100, 1)
rng = np.random.default_rng(0)
STATS = ["k_skew", "k_kurt", "k_tail", "triple_mean"]
rows = []; verdict = []
resid = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
for kind in R.KINDS:
    eff = []; npass = 0
    for st in STATS:
        d = np.array([s[kind]["data"][st] - s[kind]["surr_mean"][st] for s in subs])
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
        lo, hi = np.percentile(boot, [2.5, 97.5]); es = d.mean() / d.std(ddof=1)
        same = max((d > 0).sum(), (d < 0).sum())
        ok = (lo > 0 or hi < 0) and abs(es) >= 0.8 and same >= int(np.ceil(0.85 * len(d)))
        npass += ok; eff.append(abs(es))
        rows.append(dict(representation=kind, statistic=st, data=np.mean([s[kind]["data"][st] for s in subs]),
                         surrogate=np.mean([s[kind]["surr_mean"][st] for s in subs]), diff=d.mean(), lo=lo, hi=hi,
                         effect=es, same_sign=f"{same}/{len(d)}", passes=bool(ok)))
    co = np.mean([np.load(OUT / f"coact_{kind}_{i:03d}.npy") for i in ids], 0)[iu]
    r_sc = spearmanr(co, W[iu])[0]
    rc, rw, rl = rankdata(co), rankdata(W[iu]), rankdata(L[iu])
    r_part = np.corrcoef(resid(rc, rl), resid(rw, rl))[0, 1]
    verdict.append(dict(representation=kind, rate=np.mean([s[kind]["data"]["rate"] for s in subs]), c1_stats_passed=int(npass),
                        c1_mean_abs_effect=float(np.mean(eff)), c2_retest=np.mean([s[kind]["retest"] for s in subs]),
                        c3_sc=r_sc, c3_sc_given_length=r_part))
pd.set_option("display.width", 220)
t = pd.DataFrame(rows); v = pd.DataFrame(verdict)
t.to_csv(OUT.parent / "pilot_statistics.csv", index=False); v.to_csv(OUT.parent / "pilot_verdict.csv", index=False)
print(len(subs), "subjects"); print(t.round(4).to_string(index=False)); print(); print(v.round(3).to_string(index=False))
