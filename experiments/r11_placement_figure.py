"""Figure: explained share on hardware for every placement of the 34 areas, both processors."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTE, GRID = "#1f2430", "#6b7280", "#e5e7eb"
COL = {"random": "#b9b2ac", "proximity": "#b0624f", "anatomy": "#2f6fb0", "volume": "#2f6fb0", "binned": "#2f6fb0", "raw_homotopic": "#2f6fb0"}
LAB = [("raw_homotopic", "Streamline count +\nhomotopic pairs"), ("binned", "Weight relative to\nequal-length connections"), ("volume", "Streamlines\nweighted by length"),
       ("anatomy", "Streamline count\n(first main run)"), ("proximity", "Proximity only\n(no connectivity)"), ("random", "Ten random\nplacements")]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "font.family": "DejaVu Sans"})
def load(dirs, pat):
    t = pd.concat([pd.read_csv(ROOT / f"results/hardware/{d}/aim1_table.csv") for d in dirs])
    t["hw"] = 100 * (t.r_explained + t.r_shot_noise_penalty); t["pred"] = 100 * t.r_explained_predicted
    t["name"] = t.id.str.replace(pat, "", regex=True); return t
sets = [("A  Heron (ibm_aachen), 34 qubits, 72 two-qubit gates", load(["main_aachen_34", "var_aachen_34"], r"^(dev|var)_ibm_aachen_34_")),
        ("B  Nighthawk (ibm_berlin), 34 qubits, 100 two-qubit gates", load(["main_berlin_34"], r"^(dev|var)_ibm_berlin_34_"))]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True, gridspec_kw=dict(wspace=0.06))
for a, (title, t) in zip(ax, sets):
    for y, (key, lab) in enumerate(LAB[::-1]):
        sub = t[t.name.str.startswith("random")] if key == "random" else t[t.name == key]
        a.scatter(sub.pred, [y] * len(sub), s=46, facecolor="white", edgecolor=COL[key], lw=1.4, zorder=2)
        a.scatter(sub.hw, [y] * len(sub), s=58 if key == "random" else 90, color=COL[key], edgecolor="white", lw=1.2, zorder=3)
        if key != "random":
            a.text(float(sub.hw.iloc[0]), y + 0.28, f"{float(sub.hw.iloc[0]):.1f} %", ha="center", color=INK, fontsize=9)
    a.set_yticks(range(len(LAB))); a.set_yticklabels([l for _, l in LAB[::-1]]); a.set_ylim(-0.6, len(LAB) - 0.3)
    a.set_xlim(-4, 56); a.axvline(0, color=GRID, lw=1); a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(axis="y", length=0)
    a.set_xlabel("Share of the data's pair correlations explained (%)"); a.set_title(title, loc="left", color=INK, fontsize=10.5)
ax[1].scatter([], [], s=58, color=MUTE, edgecolor="white", label="samples from the processor"); ax[1].scatter([], [], s=46, facecolor="white", edgecolor=MUTE, lw=1.4, label="classical prediction, no noise")
ax[1].legend(frameon=False, loc="lower right", fontsize=9)
fig.savefig(ROOT / "results/hardware/fig_hardware_placements.png", dpi=170, bbox_inches="tight"); fig.savefig(ROOT / "results/hardware/fig_hardware_placements.pdf", bbox_inches="tight")
