"""Summary of the confirmation analysis of the binary representation (appendix A)."""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cbm import data
OUT = ROOT / "results/round3"
S = {int(Path(f).stem.split("_")[1]): json.load(open(f)) for f in sorted(glob.glob(str(OUT / "confirm/subject_*.json")))}
conf = [s for s in S if s not in set(data.PILOT.tolist())]
rng = np.random.default_rng(0)
def ci(d):
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]); return np.percentile(b, [2.5, 97.5])
print(len(S), "subjects done;", len(conf), "confirmation subjects")
rows = []
for kind in ("z0", "z1", "z1.5"):
    A = [S[s]["A"][kind] for s in conf]
    d = np.array([a["data"]["k_tail"] - a["surr"]["k_tail"] for a in A]); lo, hi = ci(d)
    kv = np.array([a["data"]["k_var"] / a["surr"]["k_var"] for a in A]); l2, h2 = ci(kv)
    rows.append(dict(threshold=kind, tail_data=np.mean([a["data"]["k_tail"] for a in A]), tail_surr=np.mean([a["surr"]["k_tail"] for a in A]),
                     diff=d.mean(), lo=lo, hi=hi, positive=f"{(d > 0).mean():.0%}", effect=d.mean() / d.std(ddof=1),
                     kvar_ratio=kv.mean(), kvar_lo=l2, kvar_hi=h2, kvar_above1=f"{(kv > 1).mean():.0%}"))
tA = pd.DataFrame(rows); print("\nA. confirmation\n", tA.round(4).to_string(index=False)); tA.to_csv(OUT / "confirm_A.csv", index=False)
B = [S[s]["B"] for s in conf]
f = lambda k: np.array([b[k] for b in B], float)
d_all = f("tail_data") - f("tail_surr"); d_c = f("tail_data_cens") - f("tail_surr_cens")
print("\nB1. tail difference, all frames: %.4f [%.4f, %.4f] (data %.4f, surrogates %.4f); censored: %.4f [%.4f, %.4f] (data %.4f, surrogates %.4f); ratio %.2f; positive after censoring in %.0f%%"
      % (d_all.mean(), *ci(d_all), f("tail_data").mean(), f("tail_surr").mean(), d_c.mean(), *ci(d_c), f("tail_data_cens").mean(), f("tail_surr_cens").mean(), d_c.mean() / d_all.mean(), 100 * (d_c > 0).mean()))
print("    K variance ratio (procedure B): %.3f" % f("kvar_ratio").mean())
ok = np.isfinite(f("dratio_data"))
print("B2. D at tail frames / other frames: data %.3f, surrogates %.3f" % (f("dratio_data")[ok].mean(), f("dratio_surr")[ok].mean()))
print("B3. correlation of tail difference with mean D: %.2f; with variance removed by the global signal: %.2f"
      % (np.corrcoef(d_all, f("mean_d"))[0, 1], np.corrcoef(d_all, f("gs_var"))[0, 1]))
re = np.concatenate([b["run_excess"] for b in B]); rd = np.concatenate([b["run_mean_d"] for b in B])
top = np.argsort(-re)[: len(re) // 10]
print("    share of total excess in the 10%% of runs with the largest excess: %.2f; runs with positive excess: %.0f%%; run-level correlation of excess with mean D: %.2f"
      % (re[top].sum() / re.sum(), 100 * (re > 0).mean(), np.corrcoef(re, rd)[0, 1]))
hi_d = np.argsort(-rd)[: len(rd) // 10]; keep = np.setdiff1d(np.arange(len(rd)), hi_d)
print("    mean run excess: all runs %.4f; without the 10%% of runs with the largest D %.4f" % (re.mean(), re[keep].mean()))
labels = [l.strip() for l in open(ROOT / "data/schaefer100_17networks_labels.txt")][:100]
net = np.array([l.split("_")[2] for l in labels])
w = np.array([b["n_tail"] for b in B], float); has = w > 0
pdat = np.average(np.array([b["part_data"] for b, h in zip(B, has) if h]), axis=0, weights=w[has]); psur = np.mean([b["part_surr"] for b in B], 0)
tn = pd.DataFrame(dict(network=net, data=pdat, surr=psur)).groupby("network").mean()
tn["ratio"] = tn.data / tn.surr; tn["regions"] = pd.Series(net).value_counts()
print("\nB4. probability that a region is active in a tail frame, by network\n", tn.sort_values("ratio", ascending=False).round(3).to_string())
print("    correlation over regions between data and surrogate participation: %.2f; SD over regions: data %.3f, surrogates %.3f" % (np.corrcoef(pdat, psur)[0, 1], pdat.std(), psur.std()))
tn.to_csv(OUT / "confirm_B4_networks.csv")
pd.DataFrame(dict(subject=conf, tail_diff=d_all, tail_diff_censored=d_c, mean_d=f("mean_d"), gs_var=f("gs_var"), kvar_ratio=f("kvar_ratio"))).to_csv(OUT / "confirm_B_subjects.csv", index=False)
