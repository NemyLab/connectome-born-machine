"""Figures 1, 3 and 5 of the manuscript in one style (Figure 2: r13, Figure 4: r19). Drawn at the final width of
170 mm; every label is at least 6.5 pt. Vector and bitmap exports are written to figures/."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
ROOT = Path(__file__).resolve().parents[1]; HW = ROOT / "results/hardware"
C = {"random": "#8a8f98", "proximity": "#2a78d6", "count": "#eb6834", "homotopic": "#1baf7a", "length": "#7d5fd3", "volume": "#c98a12"}
plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "font.family": "DejaVu Sans"})
def load(dirs):
    t = pd.concat([pd.read_csv(HW / d / "aim1_table.csv") for d in dirs]); t["hw"] = 100 * (t.r_explained + t.r_shot_noise_penalty); t["pred"] = 100 * t.r_explained_predicted
    g = lambda i: "random" if "random" in i else "proximity" if "proximity" in i else "homotopic" if "homotopic" in i else "length" if "binned" in i else "volume" if "volume" in i else "count"
    t["g"] = t.id.map(g); return t
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True); W = 6.7
def export(fig, number, repo_name):
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600}), (".tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})): fig.savefig(OUT / f"Figure_{number}{ext}", **kw)
    fig.savefig(HW / f"{repo_name}.png", dpi=300); fig.savefig(HW / f"{repo_name}.pdf"); plt.close(fig)
def style(a):
    a.grid(color="#e6e6e6", lw=0.5); a.set_axisbelow(True); a.tick_params(length=2, width=0.5)

# ---------- Figure 3: main result
fig, ax = plt.subplots(1, 3, figsize=(W, 2.95), gridspec_kw=dict(wspace=0.26, left=0.075, right=0.99, top=0.86, bottom=0.27))
for a, (dirs, title, lim) in zip(ax, [(["main_aachen_34"], "a  ibm_aachen, 34 areas\n    heavy-hex, 72 CZ", 20), (["main_berlin_34"], "b  ibm_berlin, 34 areas\n    square lattice, 100 CZ", 32), (["main_berlin_100"], "c  ibm_berlin, 100 regions\n    square lattice, 300 CZ", 18)]):
    t = load(dirs); t = t[t.g.isin(["random", "count"])]; r, c = t[t.g == "random"], t[t.g == "count"].iloc[0]
    a.plot([-3, lim], [-3, lim], color="#b5b5b5", lw=0.8, ls=(0, (2, 2)), zorder=1, label="hardware = noise-free")
    a.scatter(r.pred, r.hw, s=20, color=C["random"], edgecolors="white", linewidths=0.5, zorder=3, label="ten random layouts")
    a.scatter([c.pred], [c.hw], s=42, marker="D", color=C["count"], edgecolors="white", linewidths=0.8, zorder=4, label="connectome-guided layout")
    a.annotate(f"{c.hw:.1f}%", (c.pred, c.hw), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.5, color=C["count"], fontweight="bold")
    a.set_xlim(-3, lim); a.set_ylim(-3, lim); a.set_aspect("equal"); a.set_title(title, loc="left", fontsize=8, fontweight="bold"); a.set_xlabel("Noise-free explained share (%)"); style(a)
ax[0].set_ylabel("Hardware explained share (%)"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.53, 0.0), columnspacing=2.0)
export(fig, 3, "fig_main")

# ---------- Figure 5: layout rules at 34 areas
fig, ax = plt.subplots(1, 2, figsize=(W, 3.75), gridspec_kw=dict(wspace=0.2, left=0.075, right=0.99, top=0.93, bottom=0.25)); NAMES = {"random": "Random (ten layouts)", "proximity": "Proximity", "count": "Count-based", "volume": "Count × length", "length": "Length-standardised", "homotopic": "Homotopic"}
for a, (dirs, title, lim) in zip(ax, [(["main_aachen_34", "var_aachen_34"], "a  ibm_aachen, 34 areas, 72 CZ", 45), (["main_berlin_34"], "b  ibm_berlin, 34 areas, 100 CZ", 56)]):
    t = load(dirs); a.plot([-4, lim], [-4, lim], color="#b5b5b5", lw=0.8, ls=(0, (2, 2)), zorder=1, label="hardware = noise-free")
    for g in ["random", "proximity", "count", "volume", "length", "homotopic"]:
        x = t[t.g == g]; a.scatter(x.pred, x.hw, s=20 if g == "random" else 42, marker="o" if g == "random" else "D", color=C[g], edgecolors="white", linewidths=0.7, zorder=3, label=NAMES[g])
    a.set_xlim(-4, lim); a.set_ylim(-4, lim); a.set_aspect("equal"); a.set_title(title, loc="left", fontsize=8, fontweight="bold"); a.set_xlabel("Noise-free explained share (%)"); style(a)
ax[0].set_ylabel("Hardware explained share (%)"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.53, 0.0), columnspacing=1.8)
export(fig, 5, "fig_rules34")

# ---------- Figure 1: design schematic
rng = np.random.default_rng(4); fig = plt.figure(figsize=(W, 4.75)); NET = ["#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#b07aa1", "#9c755f"]
# (a) signals to bit strings
a = fig.add_axes([0.02, 0.555, 0.44, 0.375]); T = 60; t = np.arange(T); base = np.cumsum(rng.normal(size=(6, T)), 1); base = (base - base.mean(1, keepdims=True)) / base.std(1, keepdims=True); base[1] = 0.75 * base[0] + 0.66 * base[1]
for k in range(6):
    y = base[k] * 0.28 + (5 - k); a.plot(t, y, color=NET[k], lw=0.9); a.plot(t, np.full(T, (5 - k) + 0.42), color="#c9c9c9", lw=0.5, ls=(0, (2, 2)))
    on = base[k] > 1.5; a.scatter(t[on], y[on], s=7, color=NET[k], zorder=3)
    for tt in t[on]: a.add_patch(Rectangle((tt - 0.5, -1.75 - 0.22 * k), 1, 0.2, color=NET[k], lw=0))
a.add_patch(Rectangle((-0.5, -3.05), T, 1.5, fill=False, ec="#b5b5b5", lw=0.5)); a.text(T + 1, 5.42, "z = 1.5", fontsize=6.5, color="#8a8a8a", va="center"); a.text(-1, -2.3, "active", fontsize=6.5, ha="right", va="center", color="#555")
a.set_xlim(-9, T + 8); a.set_ylim(-3.3, 6); a.axis("off"); a.text(-9, 6.4, "a  Regional fMRI signals → bit strings",  fontsize=8, fontweight="bold"); a.text(T / 2, -3.75, "time (volumes)", fontsize=6.5, ha="center", color="#555")
# (b) circuit
a = fig.add_axes([0.54, 0.555, 0.44, 0.375]); nq = 5
for q in range(nq):
    y = nq - 1 - q; a.plot([0, 10], [y, y], color="#555", lw=0.6, zorder=1); a.text(-0.3, y, "|0⟩", ha="right", va="center", fontsize=7)
    for x, lab in ((0.9, "H"), (7.6, "H")): a.add_patch(FancyBboxPatch((x - 0.33, y - 0.3), 0.66, 0.6, boxstyle="round,pad=0.02", fc="white", ec="#333", lw=0.7, zorder=3)); a.text(x, y, lab, ha="center", va="center", fontsize=7, zorder=4)
    a.add_patch(FancyBboxPatch((5.75, y - 0.3), 1.0, 0.6, boxstyle="round,pad=0.02", fc="#f1efe8", ec="#333", lw=0.7, zorder=3)); a.text(6.25, y, "RZ", ha="center", va="center", fontsize=6.5, zorder=4)
    a.add_patch(FancyBboxPatch((8.75, y - 0.3), 0.8, 0.6, boxstyle="round,pad=0.02", fc="#333", ec="#333", lw=0.7, zorder=3)); a.text(9.15, y, "M", ha="center", va="center", fontsize=6.5, color="white", zorder=4)
for x, (q1, q2) in zip((2.2, 3.3, 2.2, 3.3, 4.4), ((0, 1), (1, 2), (2, 3), (3, 4), (0, 2))[:4]):
    y1, y2 = nq - 1 - q1, nq - 1 - q2; a.plot([x, x], [y1, y2], color=C["count"], lw=1.6, zorder=2); a.scatter([x, x], [y1, y2], s=22, color=C["count"], zorder=3)
a.text(2.75, nq - 0.35, "RZZ on every coupler", fontsize=6.5, color=C["count"], ha="center"); a.set_xlim(-1.2, 10.2); a.set_ylim(-1.3, nq + 0.2); a.axis("off"); a.text(-1.2, nq + 0.55, "b  One gate per coupler, no routing",  fontsize=8, fontweight="bold")
a.text(4.5, -1.0, "trained classically, sampled on the processor", fontsize=6.5, ha="center", color="#555")
# (c) layouts
def hexpatch(a, x0, colors, title, strong):
    ang = np.deg2rad(np.arange(0, 360, 30) + 15); P = np.c_[np.cos(ang), np.sin(ang)] * 1.0 + [x0, 0]; P = np.r_[P, [[x0 + 1.75, 0.26], [x0 + 2.45, 0.26]]]; E = [(k, (k + 1) % 12) for k in range(12)] + [(0, 12), (12, 13)]
    for k, (i, j) in enumerate(E): a.plot(*P[[i, j]].T, color="#333" if k in strong else "#c4c4c4", lw=2.4 if k in strong else 0.9, zorder=1)
    for p, c in zip(P, colors): a.add_patch(Circle(p, 0.19, color=c, zorder=3, lw=0))
    a.text(x0 + 0.6, 1.5, title, ha="center", fontsize=7.5)
a = fig.add_axes([0.025, 0.0, 0.62, 0.47]); guided = [NET[k] for k in (0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)]; rnd = list(np.array(guided)[rng.permutation(14)])
hexpatch(a, 0, guided, "connectome-guided", {0, 1, 3, 4, 6, 8, 10, 13}); hexpatch(a, 4.1, rnd, "random (control)", {5})
a.text(2.65, -1.75, "same qubits, couplers, gates and noise;\nonly the assignment of regions differs", ha="center", fontsize=6.5, color="#555"); a.text(2.65, -2.45, "thick line: coupler joins strongly co-active regions", ha="center", fontsize=6.5, color="#555")
a.set_xlim(-1.4, 6.9); a.set_ylim(-2.7, 1.75); a.set_aspect("equal"); a.axis("off"); fig.text(0.02, 0.478, "c  Which region sits on which qubit?",  fontsize=8, fontweight="bold")
# (d) evaluation
a = fig.add_axes([0.755, 0.085, 0.215, 0.30]); m = load(["main_berlin_100"]); vals = [m[m.g == "random"].hw.mean(), m[m.g == "count"].hw.iloc[0]]
a.bar([0, 1], vals, color=[C["random"], C["count"]], width=0.55); a.scatter(np.zeros(10) + rng.uniform(-0.15, 0.15, 10), m[m.g == "random"].hw, s=8, color="#555", zorder=3)
for x, v, dy in zip([0, 1], vals, [2.0, 0.5]): a.text(x, v + dy, f"{v:.1f}%", ha="center", fontsize=7.5)
a.set_xticks([0, 1], ["random", "guided"]); a.set_ylabel("Hardware explained share,\n60 test subjects (%)", fontsize=7); a.set_ylim(0, 15.5); a.tick_params(length=2, width=0.5); fig.text(0.66, 0.478, "d  Evaluation (100 regions)",  fontsize=8, fontweight="bold")
export(fig, 1, "fig_design")
