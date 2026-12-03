"""Figure 4: layout rules. (a) hardware at 100 regions, (b) variability over searches on the three patches, (c) replication at 200 regions.
Drawn at the final width of 170 mm; every label is at least 6.5 pt. Vector and bitmap exports are written to figures/."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
C = {"random": "#8a8f98", "proximity": "#2a78d6", "count": "#eb6834", "homotopic": "#1baf7a", "length": "#7d5fd3", "volume": "#c98a12", "euclid": "#0f9bb3"}
plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(6.7, 3.3), gridspec_kw=dict(width_ratios=[1, 1.12, 1], wspace=0.42, left=0.07, right=0.992, top=0.91, bottom=0.36))
ROT = dict(rotation=32, ha="right", rotation_mode="anchor")
# (a)
t = pd.read_csv(ROOT / "results/hardware/rules_berlin_100/aim1_table.csv"); t["hw"] = 100 * (t.r_explained + t.r_shot_noise_penalty); t["pred"] = 100 * t.r_explained_predicted
grp = lambda i: "random" if "random" in i else "proximity" if "proximity" in i else "homotopic" if "homotopic" in i else "length" if "binned" in i else "count"
t["g"] = t.id.map(grp); order = ["random", "proximity", "count", "homotopic", "length"]; names = ["Random", "Proximity", "Count-based", "Homotopic", "Length-standardised"]
for k, g in enumerate(order):
    x = t[t.g == g]; off = np.linspace(-0.18, 0.18, len(x)) if len(x) > 1 else [0]
    ax[0].scatter(k + np.array(off), x.pred, s=20, facecolors="none", edgecolors=C[g], linewidths=1.0, zorder=2)
    ax[0].scatter(k + np.array(off), x.hw, s=24, color=C[g], zorder=3, edgecolors="white", linewidths=0.6)
    if len(x) > 1: ax[0].hlines(x.hw.mean(), k - 0.3, k + 0.3, color=C[g], lw=1.6)
ax[0].scatter([], [], s=24, color="#555", label="hardware"); ax[0].scatter([], [], s=20, facecolors="none", edgecolors="#555", label="noise-free"); ax[0].plot([], [], color="#555", lw=1.6, label="mean (hardware)"); ax[0].legend(frameon=False, loc="upper left", fontsize=7, borderaxespad=0.1, labelspacing=0.3)
ax[0].set_xticks(range(5), names, fontsize=7, **ROT); ax[0].set_ylabel("Explained share (%)"); ax[0].set_ylim(0, 27.5); ax[0].set_yticks(range(0, 21, 5)); ax[0].set_title("a  ibm_berlin, 100 regions", loc="left", fontsize=8, fontweight="bold")
# (b)
s = pd.read_csv(ROOT / "results/paper/search_distribution.csv"); sets = [("ibm_aachen_34", "ibm_aachen\n34 areas"), ("ibm_berlin_34", "ibm_berlin\n34 areas"), ("ibm_berlin_100", "ibm_berlin\n100 regions")]
rules = [("random placement (100,000)", "random", "Random"), ("proximity", "proximity", "Proximity"), ("raw", "count", "Count-based"), ("binned", "length", "Length-standardised"), ("raw + homotopic", "homotopic", "Homotopic")]
for i, (sk, lab) in enumerate(sets):
    for j, (rk, ck, rl) in enumerate(rules):
        r = s[(s.set == sk) & (s.weighting == rk)].iloc[0]; x = i + (j - 2) * 0.15
        ax[1].errorbar(x, r["mean"], yerr=r["sd"], fmt="o", ms=4, color=C[ck], lw=1.2, capsize=0, label=rl if i == 0 else None, mec="white", mew=0.5)
ax[1].set_xticks(range(3), [l for _, l in sets], fontsize=7); ax[1].set_xlim(-0.5, 2.5); ax[1].set_ylabel("Coupler share"); ax[1].set_ylim(0, 0.72)
ax[1].set_ylabel("Coupler share (mean ± s.d.)"); ax[1].set_title("b  20 single annealing runs", loc="left", fontsize=8, fontweight="bold")
# (c)
p = pd.read_csv(ROOT / "results/replication200/search_shares_200.csv"); d = pd.read_csv(ROOT / "results/replication200/search_distribution_200.csv").iloc[0]
cols = [("euclidean", "euclid", "Euclidean proximity"), ("proximity", "proximity", "Proximity"), ("raw", "count", "Count-based"), ("raw + homotopic", "homotopic", "Homotopic"), ("binned", "length", "Length-standardised")]
ax[2].axhspan(d["lo"], d["hi"], color=C["random"], alpha=0.25, lw=0); ax[2].text(4.45, d["hi"] + 0.002, "random assignments\n(95% range)", ha="right", va="bottom", fontsize=6.8, color="#555", linespacing=1.0)
rng = np.random.default_rng(0)
for k, (ck, cc_, lab) in enumerate(cols):
    y = p[ck].values; ax[2].scatter(k + rng.uniform(-0.16, 0.16, len(y)), y, s=9, color=C[cc_], alpha=0.55, linewidths=0); ax[2].hlines(y.mean(), k - 0.3, k + 0.3, color=C[cc_], lw=1.6)
ax[2].set_xticks(range(5), [c[2] for c in cols], fontsize=7, **ROT); ax[2].set_ylim(0, 0.115); ax[2].set_ylabel("Coupler share"); ax[2].set_title("c  Grid, 200 regions", loc="left", fontsize=8, fontweight="bold")
LEGEND = [("random", "Random"), ("proximity", "Proximity"), ("euclid", "Euclidean proximity"), ("count", "Count-based"), ("length", "Length-standardised"), ("homotopic", "Homotopic")]
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C[k], markersize=4.5, label=l) for k, l in LEGEND], loc="lower center", ncol=6, frameon=False, fontsize=7.2, bbox_to_anchor=(0.53, 0.0), columnspacing=1.3, handletextpad=0.1)
for a in ax: a.grid(axis="y", color="#e6e6e6", lw=0.5); a.set_axisbelow(True); a.tick_params(length=2, width=0.5)
out = ROOT / "results/hardware"; OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600}), (".tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})): fig.savefig(OUT / f"Figure_4{ext}", **kw)
fig.savefig(out / "fig_rules.png", dpi=300); fig.savefig(out / "fig_rules.pdf")
