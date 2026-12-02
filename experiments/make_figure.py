"""Figure of the first classical check."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
c = pd.read_csv(RES / "check_classical.csv")
q = pd.read_csv(RES / "check_iqp.csv")
q = pd.concat([q[q.model != "all pairs"], pd.read_csv(RES / "check_iqp_posthoc.csv")], ignore_index=True)
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#888888"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})

floor = c[c.family == "data"].iloc[0]
null = q[q.model.str.startswith("rewired")]
rows = [("Dichotomised Gaussian", c[c.model == "dichotomised Gaussian"].iloc[0], BLUE),
        ("RBM, 64 hidden units", c[c.model == "RBM, 64 hidden units"].iloc[0], BLUE),
        ("Ising, pseudo-likelihood", c[c.model == "Ising, pseudo-likelihood"].iloc[0], BLUE),
        ("Independent regions", c[c.model == "independent regions"].iloc[0], BLUE)]
for label, name in (("Circuit: all pairs (not runnable)", "all pairs (post hoc, pilot settings)"),
                    ("Circuit: anatomy + hub", "structural 10% + hub"),
                    ("Circuit: hub only", "hub only"),
                    ("Circuit: chip lattice + hub", "lattice 12x10 + hub")):
    if (q.model == name).any():
        rows.append((label, q[q.model == name].iloc[0], ORANGE))
rows = rows[::-1]

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1.25, 0.9]})
for ax, key, title in ((axes[0], "order4", "Held-out fourth-order statistics"),
                       (axes[1], "pair", "Held-out pair correlations")):
    for i, (label, r, col) in enumerate(rows):
        ax.barh(i, r[f"{key}_rmse"], color=col, height=0.62)
        ax.text(r[f"{key}_rmse"] + 0.003, i, f"{r[f'{key}_rmse']:.3f}", va="center", fontsize=8, color="#333333")
    ax.axvline(floor[f"{key}_rmse"], color=GREY, ls=":", lw=1.2)
    ax.text(floor[f"{key}_rmse"] + 0.002, len(rows) - 0.45, "noise floor", fontsize=7.5, color="#555555", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows] if ax is axes[0] else [])
    ax.set_xlabel("Error on test subjects (RMSE, lower is better)")
    ax.set_title(title)
    ax.set_xlim(0, max(r[1][f"{key}_rmse"] for r in rows) * 1.18)
    ax.set_ylim(-0.6, len(rows) - 0.1)
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=BLUE, label="Classical model"), Patch(color=ORANGE, label="Quantum circuit model")],
               frameon=False, fontsize=8, loc="lower right")

ax = axes[2]
ax.scatter(null.pair_rmse, [0] * len(null), s=42, facecolor="white", edgecolor=GREY, linewidth=1.3, zorder=3,
           label=f"Rewired wiring ({len(null)})")
sc = q[q.model == "structural 10% + hub"].iloc[0]
ax.scatter([sc.pair_rmse], [0], s=70, color=ORANGE, marker="D", zorder=4, label="Real anatomy")
hub = q[q.model == "hub only"].iloc[0]
ax.axvline(hub.pair_rmse, color=GREY, ls=":", lw=1.2)
ax.text(hub.pair_rmse - 0.0002, 0.62, "hub only", fontsize=7.5, color="#555555", ha="right")
ax.set_ylim(-1, 1); ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Held-out pair error (RMSE)")
ax.set_title("Anatomy against rewired controls")
ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=1)
fig.tight_layout()
fig.savefig(RES / "fig_classical_check.png", dpi=200)
fig.savefig(RES / "fig_classical_check.pdf")
print("saved")
