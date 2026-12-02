"""Figure 4: layout rules. (a) hardware at 100 regions, (b) variability over searches on the three patches, (c) replication at 200 regions."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
C = {"random": "#8a8f98", "proximity": "#2a78d6", "count": "#eb6834", "homotopic": "#1baf7a", "length": "#7d5fd3", "volume": "#c98a12", "euclid": "#0f9bb3"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1, 1.25, 1.1], wspace=0.38))
# (a)
t = pd.read_csv(ROOT / "results/hardware/rules_berlin_100/aim1_table.csv"); t["hw"] = 100 * (t.r_explained + t.r_shot_noise_penalty); t["pred"] = 100 * t.r_explained_predicted
grp = lambda i: "random" if "random" in i else "proximity" if "proximity" in i else "homotopic" if "homotopic" in i else "length" if "binned" in i else "count"
t["g"] = t.id.map(grp); order = ["random", "proximity", "count", "homotopic", "length"]; names = ["Random", "Proximity", "Count-\nbased", "Homotopic", "Length-\nstandardised"]
for k, g in enumerate(order):
    x = t[t.g == g]; off = np.linspace(-0.18, 0.18, len(x)) if len(x) > 1 else [0]
    ax[0].scatter(k + np.array(off), x.pred, s=26, facecolors="none", edgecolors=C[g], linewidths=1.0, zorder=2)
    ax[0].scatter(k + np.array(off), x.hw, s=30, color=C[g], zorder=3, edgecolors="white", linewidths=0.6)
    if len(x) > 1: ax[0].hlines(x.hw.mean(), k - 0.3, k + 0.3, color=C[g], lw=1.6)
ax[0].scatter([], [], s=30, color="#555", label="hardware"); ax[0].scatter([], [], s=26, facecolors="none", edgecolors="#555", label="noise-free"); ax[0].legend(frameon=False, loc="upper left", fontsize=7)
ax[0].set_xticks(range(5), names, fontsize=6.2); ax[0].set_ylabel("Explained share (%)"); ax[0].set_ylim(0, 21); ax[0].set_title("a  ibm_berlin, 100 regions, 300 CZ", loc="left", fontsize=9, fontweight="bold")
# (b)
s = pd.read_csv(ROOT / "results/paper/search_distribution.csv"); sets = [("ibm_aachen_34", "34 areas\nheavy-hex"), ("ibm_berlin_34", "34 areas\nsquare"), ("ibm_berlin_100", "100 regions\nsquare")]
rules = [("random placement (100,000)", "random", "Random"), ("proximity", "proximity", "Proximity"), ("raw", "count", "Count-based"), ("binned", "length", "Length-standardised"), ("raw + homotopic", "homotopic", "Homotopic")]
for i, (sk, lab) in enumerate(sets):
    for j, (rk, ck, rl) in enumerate(rules):
        r = s[(s.set == sk) & (s.weighting == rk)].iloc[0]; x = i + (j - 2) * 0.15
        ax[1].errorbar(x, r["mean"], yerr=r["sd"], fmt="o", ms=4.5, color=C[ck], lw=1.2, capsize=0, label=rl if i == 0 else None, mec="white", mew=0.5)
ax[1].set_xticks(range(3), [l for _, l in sets], fontsize=7); ax[1].set_ylabel("Coupler share"); ax[1].set_ylim(0, 0.72)
ax[1].legend(frameon=False, fontsize=7, loc="upper left", ncol=2, columnspacing=1.0, handletextpad=0.3); ax[1].set_title("b  20 single annealing runs (mean ± s.d.)", loc="left", fontsize=9, fontweight="bold")
# (c)
p = pd.read_csv(ROOT / "results/replication200/search_shares_200.csv"); d = pd.read_csv(ROOT / "results/replication200/search_distribution_200.csv").iloc[0]
cols = [("euclidean", "euclid", "Euclidean\nproximity"), ("proximity", "proximity", "Proximity"), ("raw", "count", "Count-\nbased"), ("raw + homotopic", "homotopic", "Homotopic"), ("binned", "length", "Length-\nstandardised")]
ax[2].axhspan(d["lo"], d["hi"], color=C["random"], alpha=0.25, lw=0); ax[2].text(4.45, d["hi"] + 0.002, "random (95 %)", ha="right", va="bottom", fontsize=7, color="#555")
rng = np.random.default_rng(0)
for k, (ck, cc_, lab) in enumerate(cols):
    y = p[ck].values; ax[2].scatter(k + rng.uniform(-0.16, 0.16, len(y)), y, s=9, color=C[cc_], alpha=0.55, linewidths=0); ax[2].hlines(y.mean(), k - 0.3, k + 0.3, color=C[cc_], lw=1.6)
ax[2].set_xticks(range(5), [c[2] for c in cols], fontsize=6.2); ax[2].set_ylim(0, 0.115); ax[2].set_ylabel("Coupler share"); ax[2].set_title("c  Replication, 200 regions", loc="left", fontsize=9, fontweight="bold")
for a in ax: a.grid(axis="y", color="#e6e6e6", lw=0.5); a.set_axisbelow(True); a.tick_params(length=2, width=0.5)
out = ROOT / "results/hardware"; fig.savefig(out / "fig_rules.png", dpi=220, bbox_inches="tight"); fig.savefig(out / "fig_rules.pdf", bbox_inches="tight")
