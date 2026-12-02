"""Figure: explained share of the data's pair correlations, hardware against classical prediction, for the two main runs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTE, GRID, C_A, C_R = "#1f2430", "#6b7280", "#e5e7eb", "#2f6fb0", "#b0624f"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw=dict(wspace=0.28))
for a, (d, title, lim) in zip(ax, [("main_aachen_34", "A  Heron (ibm_aachen)\n34 areas, 34 qubits, 72 two-qubit gates", 20),
                                     ("main_berlin_100", "B  Nighthawk (ibm_berlin)\n100 regions, 100 qubits, 300 two-qubit gates", 18)]):
    t = pd.read_csv(ROOT / f"results/hardware/{d}/aim1_table.csv")
    t["hw"] = 100 * (t.r_explained + t.r_shot_noise_penalty); t["pred"] = 100 * t.r_explained_predicted
    an = t[t.id.str.endswith("anatomy")]; rd = t[~t.id.str.endswith("anatomy")]
    a.plot([-2, lim], [-2, lim], color=MUTE, lw=1, ls=":", zorder=1); a.text(0.50 * lim, 0.50 * lim + 0.9, "no loss to noise", color=MUTE, fontsize=8.5, ha="center", va="bottom", rotation=45)
    a.axhline(0, color=GRID, lw=1, zorder=0)
    a.scatter(rd.pred, rd.hw, s=60, color=C_R, edgecolor="white", lw=1.5, zorder=3, label="ten random placements")
    a.scatter(an.pred, an.hw, s=120, color=C_A, edgecolor="white", lw=1.5, zorder=4, marker="D", label="anatomical placement")
    a.annotate(f"anatomy\n{float(an.hw.iloc[0]):.1f} %", (float(an.pred.iloc[0]), float(an.hw.iloc[0])), xytext=(-14, 4), textcoords="offset points", ha="right", color=INK, fontsize=9.5)
    a.set_xlim(-1, lim); a.set_ylim(-2, lim); a.set_aspect("equal")
    a.set_xlabel("Explained share, classical prediction without noise (%)"); a.set_ylabel("Explained share, samples from the processor (%)")
    a.set_title(title, loc="left", color=INK, fontsize=10.5); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
    a.legend(frameon=False, loc="upper left", fontsize=9)
fig.savefig(ROOT / "results/hardware/fig_hardware_main.png", dpi=170, bbox_inches="tight"); fig.savefig(ROOT / "results/hardware/fig_hardware_main.pdf", bbox_inches="tight")
