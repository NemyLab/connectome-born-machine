"""Figure: the 34 brain areas on the 34-qubit patch of ibm_aachen for three placements. Nodes = qubits labelled by
area (network, hemisphere); edge width = pairwise correlation coefficient of the two areas in the rs-fMRI of the
test subjects (hardware/predictions/target_34.npz), so that the figure can be drawn without the raw data."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from r4_common import *

n = 34; te = np.load(ROOT / "hardware/predictions/target_34.npz")
c = te["conn"] / np.sqrt(np.outer(1 - te["mean"] ** 2, 1 - te["mean"] ** 2))
FAM = {"Vis": "#4c78a8", "SomMot": "#59a14f", "DorsAttn": "#9c755f", "SalVentAttn": "#b279a2", "Limbic": "#bab0ac", "Cont": "#f28e2b", "Default": "#e15759", "TempPar": "#76b7b2"}
LEG = {"Vis": "Visual: central (VisC), peripheral (VisP)", "SomMot": "Somatomotor A, B (SM-A, SM-B)", "DorsAttn": "Dorsal attention A, B (DA-A, DA-B)", "SalVentAttn": "Salience/ventral attention A, B (SVA-A, SVA-B)",
       "Limbic": "Limbic A, B (Lim-A, Lim-B)", "Cont": "Control A, B, C (Con-A, Con-B, Con-C)", "Default": "Default mode A, B, C (DMN-A, DMN-B, DMN-C)", "TempPar": "Temporoparietal (TP)"}
fam = lambda net: next(k for k in FAM if net.startswith(k))
ABB = {"VisCent": "VisC", "VisPeri": "VisP", "SomMotA": "SM-A", "SomMotB": "SM-B", "DorsAttnA": "DA-A", "DorsAttnB": "DA-B", "SalVentAttnA": "SVA-A", "SalVentAttnB": "SVA-B",
       "LimbicA": "Lim-A", "LimbicB": "Lim-B", "ContA": "Con-A", "ContB": "Con-B", "ContC": "Con-C", "DefaultA": "DMN-A", "DefaultB": "DMN-B", "DefaultC": "DMN-C", "TempPar": "TP"}
INK, MUTE = "#1f2430", "#6b7280"
def positions(tag):
    """Graph of the couplers of a patch and node positions with equal coupler lengths."""
    G = nx.Graph()
    for f in ("anatomy", "random_1", "random_2"):
        b = np.load(ROOT / f"results/round7/{tag}_{f}.npz")
        for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1))): G.add_edge(int(b["layout"][i]), int(b["layout"][j]))
    if "berlin" in tag:   # square lattice of ibm_berlin: qubits are numbered row by row, ten per row
        return G, {q: np.array([q % 10, -(q // 10)], float) for q in G.nodes}
    P = {q: np.array(p, float) for q, p in nx.kamada_kawai_layout(G).items()}; L0 = float(np.mean([np.linalg.norm(P[u] - P[v]) for u, v in G.edges])); nodes = list(G.nodes)
    for _ in range(400):   # equalise the coupler lengths and keep unconnected qubits apart, so that every coupler stays visible
        for u, v in G.edges:
            d = P[v] - P[u]; r = np.linalg.norm(d); m = 0.25 * (r - L0) * d / r; P[u] += m; P[v] -= m
        for a_ in range(len(nodes)):
            for b_ in range(a_ + 1, len(nodes)):
                u, v = nodes[a_], nodes[b_]
                if G.has_edge(u, v): continue
                d = P[v] - P[u]; r = np.linalg.norm(d)
                if r < 1.15 * L0: m = 0.25 * (1.15 * L0 - r) * d / r; P[u] -= m; P[v] += m
    return G, P
ROWS = [("ibm_aachen_34", "ibm_aachen, heavy-hex patch (36 couplers)"), ("ibm_berlin_34", "ibm_berlin, square-lattice patch (50 couplers)")]
COLS = [("Random layout (one of ten)", "results/round7/{tag}_random_1.npz"), ("Connectome-guided (count-based) layout", "results/round7/{tag}_anatomy.npz"), ("Homotopic layout", "results/round10/{tag}_raw_homotopic.npz")]
fig, axes = plt.subplots(2, 3, figsize=(18.5, 13.6), gridspec_kw=dict(wspace=0.04, hspace=0.20, height_ratios=[6.9, 4.5], left=0.03, right=0.97, top=0.925, bottom=0.115))
rows_drawn = []
for ax, (tag, rowname) in zip(axes, ROWS):
    G, pos = positions(tag)
    for k, (a, (title, f)) in enumerate(zip(ax, COLS)):
        b = np.load(ROOT / f.format(tag=tag)); reg_at = {int(q): r for r, q in enumerate(b["layout"])}
        for u, v in G.edges:
            i, j = reg_at[u], reg_at[v]; w = c[i, j]
            a.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#1f2430" if w > 0 else "#a8a8a8", lw=0.9 + 14 * max(w, 0), alpha=0.85 if w > 0 else 0.8, solid_capstyle="round", zorder=1)
        for q in G.nodes:
            hemi, net = GROUP_NAMES[reg_at[q]]
            a.scatter(*pos[q], s=660, color=FAM[fam(net)], edgecolor="white", lw=1.6, zorder=2)
            a.text(pos[q][0], pos[q][1], f"{ABB[net]}\n{hemi[0]}", ha="center", va="center", fontsize=5.3, color="white", fontweight="bold", zorder=3)
        a.axis("off"); a.set_aspect("equal"); a.set_anchor("N"); a.margins(0.06)
    rows_drawn.append((ax, pos, tag, rowname))
# titles at the same distance above the topmost node in both rows (the distance is set in points, not in axes units)
fig.canvas.draw(); R_PT = np.sqrt(660) / 2; PT = fig.dpi / 72; inv = fig.transFigure.inverted()
for ax, pos, tag, rowname in rows_drawn:
    ymax = max(p[1] for p in pos.values()); top_px = max(a.transData.transform((0, ymax))[1] for a in ax) + R_PT * PT
    y_title = inv.transform((0, top_px + 16 * PT))[1]; y_row = inv.transform((0, top_px + 46 * PT))[1]
    for a, (title, _) in zip(ax, COLS):
        cell = a.get_subplotspec().get_position(fig); fig.text((cell.x0 + cell.x1) / 2, y_title, title, ha="center", va="bottom", color=INK, fontsize=12)
    fig.text(0.03, y_row, ("a  " if tag == ROWS[0][0] else "b  ") + rowname, ha="left", va="bottom", fontsize=13, fontweight="bold", color=INK)
handles = [plt.Line2D([], [], marker="o", ls="", color=col, markersize=9, label=LEG[k]) for k, col in FAM.items()]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.035), columnspacing=2.2, handletextpad=0.3, labelspacing=0.7)
fig.text(0.5, 0.018, "L, R: left and right hemisphere", ha="center", va="center", color=INK, fontsize=10)
fig.savefig(ROOT / "results/hardware/fig_layouts.png", dpi=170, bbox_inches="tight"); fig.savefig(ROOT / "results/hardware/fig_layouts.pdf", bbox_inches="tight")
