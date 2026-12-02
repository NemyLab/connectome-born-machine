"""Control (not in the plan): is the surrogate test itself unbiased? Take one surrogate of each run as if it
were the data and test it against surrogates made from it. Any 'effect' here is an artefact of the method."""
import glob, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cbm import data, representations as R
raw = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(str(ROOT / "data/raw/bold_raw_*.npy")))]
triples = data.random_sets(3, 2000, seed=12)
out = {k: [] for k in ("z0", "z1", "z1.5", "peak1")}
for s in data.PILOT:
    rng = np.random.default_rng(5000 + int(s))
    z = [R.surrogate(R.preprocess(np.asarray(raw[s // 50][s % 50, r])), rng) for r in range(4)]
    for kind in out:
        surr = [np.concatenate([R.binarise(R.surrogate(zr, rng), kind) for zr in z]) for _ in range(20)]
        k99 = np.ceil(np.mean([np.quantile(sb.sum(1), 0.99) for sb in surr]))
        d = R.pattern_stats(np.concatenate([R.binarise(zr, kind) for zr in z]), triples, k_tail=k99)
        ss = [R.pattern_stats(sb, triples, k_tail=k99) for sb in surr]
        out[kind].append({k: d[k] - np.mean([q[k] for q in ss]) for k in d} | {"kvar_ratio": d["k_var"] / np.mean([q["k_var"] for q in ss])})
for kind, rows in out.items():
    f = lambda k: np.array([r[k] for r in rows])
    print(f"{kind:6s} tail diff {f('k_tail').mean():+.4f} (positive in {(f('k_tail') > 0).sum()}/20) | K variance ratio {f('kvar_ratio').mean():.3f} | "
          f"skew diff {f('k_skew').mean():+.3f} | kurt diff {f('k_kurt').mean():+.3f}")
