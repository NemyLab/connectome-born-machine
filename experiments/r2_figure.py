"""Figure of the second classical check (results/round2)."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results/round2"
cl = pd.read_csv(R / "classical.csv"); iq = pd.read_csv(R / "iqp_main.csv")
na = pd.read_csv(R / "nulls_alone.csv"); iq = pd.concat([iq, na[na.model == "structural 10%"]]); nh = pd.read_csv(R / "nulls_h4.csv"); gc = pd.read_csv(R / "gate_counts.csv")
get = lambda df, name: float(df.loc[df.model == name, "test_pair_rmse"].iloc[0])
floor = get(cl, "training data (noise floor)")
INK, MUTE, GRID = "#1f2430", "#6b7280", "#e5e7eb"
C_CL, C_HID, C_Q = "#8a8f98", "#d98324", "#2f6fb0"       # classical, classically samplable circuit, circuit with visible-visible gates
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.42))

# A: held-out pair error of every model
items = [("independent regions", cl, C_CL, "Independent regions"), ("RBM, 32 hidden", cl, C_CL, "RBM (32 hidden units)"),
         ("Ising, all pairs", cl, C_CL, "Ising model, all pairs"), ("dichotomised Gaussian", cl, C_CL, "Thresholded Gaussian"),
         (None,) * 4,
         ("hidden only, H=4", iq, C_HID, "Hidden only, 4"), ("hidden only, H=8", iq, C_HID, "Hidden only, 8"), ("hidden only, H=16", iq, C_HID, "Hidden only, 16"),
         (None,) * 4,
         ("lattice-native", iq, C_Q, "Lattice-native"), ("structural 10%", iq, C_Q, "Anatomy 10 %"), ("structural 40%", iq, C_Q, "Anatomy 40 %"),
         ("structural 10% + H=4", iq, C_Q, "Anatomy 10 % + 4 hidden"), ("structural 10% + H=8", iq, C_Q, "Anatomy 10 % + 8 hidden"),
         ("structural 10% + H=16", iq, C_Q, "Anatomy 10 % + 16 hidden"), ("all pairs", iq, C_Q, "All 4,950 pairs")]
y = 0; ticks = []; labs = []
for name, df, col, lab in items[::-1]:
    if name is not None:
        v = get(df, name); ax[0].barh(y, v, color=col, height=0.72)
        ax[0].text(v + 0.002, y, f"{v:.3f}", va="center", color=INK, fontsize=8)
        ticks.append(y); labs.append(lab)
    y += 1
ax[0].set_yticks(ticks); ax[0].set_yticklabels(labs)
ax[0].axvline(floor, color=INK, lw=1, ls=":")
ax[0].axvline(0.03, color=MUTE, lw=1, ls="--")
ax[0].set_xlabel("Held-out error of pair correlations (RMSE)"); ax[0].set_xlim(0, 0.135); ax[0].set_ylim(-0.7, y + 0.7)
ax[0].set_title("A  How well each model reproduces the test subjects", loc="left", color=INK, fontsize=10)
for lab, col, yy in (("classical models", C_CL, 0.835), ("circuits that a laptop can sample", C_HID, 0.79), ("circuits that need a quantum processor", C_Q, 0.745), ("dotted line: noise floor (train vs test data)", INK, 0.70), ("dashed line: target 0.03", MUTE, 0.655)):
    ax[0].text(0.99, yy, lab, transform=ax[0].transAxes, ha="right", va="top", color=col, fontsize=8.5, fontweight="bold")

# B: error against hardware cost
m = {"hidden only, H=4": "hidden only, H=4", "hidden only, H=8": "hidden only, H=8", "hidden only, H=16": "hidden only, H=16",
     "SC 10%": "structural 10%", "SC 10% + H=4": "structural 10% + H=4", "SC 10% + H=8": "structural 10% + H=8",
     "SC 10% + H=16": "structural 10% + H=16", "SC 20%": "structural 20%", "lattice-native": "lattice-native", "all pairs": "all pairs"}
short = {"hidden only, H=4": "4 hidden", "hidden only, H=8": "8 hidden", "hidden only, H=16": "16 hidden", "SC 10%": "anatomy 10 %",
         "SC 10% + H=4": "anatomy + 4 hidden", "SC 10% + H=8": "anatomy + 8", "SC 10% + H=16": "anatomy + 16", "SC 20%": "anatomy 20 %",
         "lattice-native": "lattice-native", "all pairs": "all pairs"}
off = {"hidden only, H=8": (-7, 5), "hidden only, H=16": (-7, -24), "SC 10% + H=8": (-4, 12), "SC 10% + H=16": (5, -25), "all pairs": (5, 6), "SC 10% + H=4": (7, 2)}
ax[1].add_patch(plt.Rectangle((250, 0), 5000 - 250, 0.03, color="#dcefe2", zorder=0)); ax[1].text(290, 0.004, "target zone", color="#2e7d4f", fontsize=8.5)
for _, r in gc.iterrows():
    v = get(iq, m[r.circuit]); hid = r.circuit.startswith("hidden")
    ax[1].scatter(r.cz_after_routing, v, s=46, color=C_HID if hid else C_Q, edgecolor="white", lw=1.2, zorder=3)
    dx, dy = off.get(r.circuit, (6, 4))
    ax[1].annotate(short[r.circuit], (r.cz_after_routing, v), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK,
                   ha="right" if dx < -5 else ("center" if dx < 0 else "left"))
ax[1].set_xscale("log"); ax[1].set_xlim(250, 40000); ax[1].set_ylim(0, 0.125)
ax[1].axhline(floor, color=INK, lw=1, ls=":")
ax[1].set_xlabel("Two-qubit gates after routing to the 12 x 10 lattice"); ax[1].set_ylabel("Held-out pair error (RMSE)")
ax[1].grid(color=GRID, lw=0.6); ax[1].set_axisbelow(True)
ax[1].set_title("B  Accuracy against hardware cost", loc="left", color=INK, fontsize=10)

# C: anatomy against control graphs
fams = [("Circuit,\nedges alone", na, ""), ("Circuit, edges\n+ 4 hidden", nh, " + H=4"), ("Gaussian\non the graph", cl, None)]
rng = np.random.default_rng(0)
for k, (lab, df, suf) in enumerate(fams):
    nm = (lambda g: f"Gaussian on {g}") if suf is None else (lambda g: g + suf)
    ref = get(df, nm("structural 10%"))
    rw = np.array([get(df, nm(f"rewired {s}")) for s in range(1, 11)]) / ref
    lm = np.array([get(df, nm(f"length-matched {s}")) for s in range(1, 11)]) / ref
    sh = get(df, nm("shortest 495")) / ref
    ax[2].scatter(k - 0.2 + rng.uniform(-0.05, 0.05, 10), rw, s=26, color="#b0624f", edgecolor="white", lw=0.8, label="rewired, same degrees" if k == 0 else None, zorder=3)
    ax[2].scatter(k + rng.uniform(-0.05, 0.05, 10), lm, s=26, color="#3b8f7a", edgecolor="white", lw=0.8, label="random, same lengths" if k == 0 else None, zorder=3)
    ax[2].scatter(k + 0.2, sh, s=40, marker="D", color="#6a5aa8", edgecolor="white", lw=0.8, label="495 shortest connections" if k == 0 else None, zorder=3)
ax[2].axhline(1, color=INK, lw=1.2); ax[2].text(2.45, 1.004, "anatomy", va="bottom", ha="right", color=INK, fontsize=8.5)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels([f[0] for f in fams]); ax[2].set_xlim(-0.5, 2.5)
ax[2].set_ylabel("Held-out pair error relative to anatomical wiring"); ax[2].grid(axis="y", color=GRID, lw=0.6); ax[2].set_axisbelow(True)
ax[2].legend(frameon=False, fontsize=8, loc="upper left")
ax[2].set_title("C  Anatomical wiring against control graphs", loc="left", color=INK, fontsize=10)
fig.savefig(R / "fig_round2.png", dpi=170, bbox_inches="tight"); fig.savefig(R / "fig_round2.pdf", bbox_inches="tight")
