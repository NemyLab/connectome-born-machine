"""Figure 2: the 34 brain areas on the 34-qubit patches of ibm_aachen and ibm_berlin for three layouts. Nodes = qubits,
coloured by network family, labelled with the subnetwork and drawn as a circle (left hemisphere) or a square
(right hemisphere); line
width = pairwise correlation coefficient of the two areas in the rs-fMRI of the test subjects
(hardware/predictions/target_34.npz), so that the figure can be drawn without the raw data. Drawn at the final
width of 170 mm; every label is at least 6 pt."""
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
LEG = {"Vis": "Visual (C, central; P, peripheral)", "SomMot": "Somatomotor (A, B)", "DorsAttn": "Dorsal attention (A, B)", "SalVentAttn": "Salience/ventral attention (A, B)",
       "Limbic": "Limbic (A, B)", "Cont": "Control (A, B, C)", "Default": "Default mode (A, B, C)", "TempPar": "Temporoparietal (T)"}
fam = lambda net: next(k for k in FAM if net.startswith(k))
ABB = {"VisCent": "C", "VisPeri": "P", "SomMotA": "A", "SomMotB": "B", "DorsAttnA": "A", "DorsAttnB": "B", "SalVentAttnA": "A", "SalVentAttnB": "B",
       "LimbicA": "A", "LimbicB": "B", "ContA": "A", "ContB": "B", "ContC": "C", "DefaultA": "A", "DefaultB": "B", "DefaultC": "C", "TempPar": "T"}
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
    return G, {q: v / L0 for q, v in P.items()}   # unit coupler length, as on the square lattice
ROWS = [("ibm_aachen_34", "ibm_aachen, heavy-hex patch (36 couplers)"), ("ibm_berlin_34", "ibm_berlin, square-lattice patch (50 couplers)")]
COLS = [("Random layout (one of ten)", "results/round7/{tag}_random_1.npz"), ("Connectome-guided (count-based) layout", "results/round7/{tag}_anatomy.npz"), ("Homotopic layout", "results/round10/{tag}_raw_homotopic.npz")]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
W = 6.7; PANEL = W / 3; PAD = 0.75                      # inches; PAD = margin around the outermost qubits in coupler lengths
geo = []
for tag, _ in ROWS:
    G, pos = positions(tag); xy = np.array(list(pos.values())); lo, hi = xy.min(0) - PAD, xy.max(0) + PAD; geo.append((G, pos, lo, hi))
U = min(PANEL / (hi[0] - lo[0]) for _, _, lo, hi in geo)   # inches per coupler length, the same in all panels
D = 0.74 * U * 72                                        # node diameter in points: couplers stay visible between neighbouring qubits
HEAD, GAP, FOOT = 0.42, 0.10, 0.80                       # inches: titles above each row, space between rows, legend
heights = [(hi[1] - lo[1]) * U for _, _, lo, hi in geo]; H = sum(heights) + len(ROWS) * HEAD + GAP + FOOT
fig = plt.figure(figsize=(W, H)); y_top = H
for (tag, rowname), (G, pos, lo, hi), h in zip(ROWS, geo, heights):
    y_top -= HEAD; w = (hi[0] - lo[0]) * U
    fig.text(0.012, (y_top + 0.27) / H, ("a  " if tag == ROWS[0][0] else "b  ") + rowname, ha="left", va="bottom", fontsize=8, fontweight="bold", color=INK)
    for k, (title, f) in enumerate(COLS):
        a = fig.add_axes([(k * PANEL + (PANEL - w) / 2) / W, (y_top - h) / H, w / W, h / H]); a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.axis("off")
        fig.text((k + 0.5) * PANEL / W, (y_top + 0.06) / H, title, ha="center", va="bottom", color=INK, fontsize=7.5)
        b = np.load(ROOT / f.format(tag=tag)); reg_at = {int(q): r for r, q in enumerate(b["layout"])}
        for u, v in G.edges:
            i, j = reg_at[u], reg_at[v]; wt = c[i, j]
            a.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=INK if wt > 0 else "#a8a8a8", lw=0.5 + 6.0 * max(wt, 0), alpha=0.9 if wt > 0 else 0.85, solid_capstyle="round", zorder=1)
        for q in G.nodes:
            hemi, net = GROUP_NAMES[reg_at[q]]
            left = hemi[0] == "L"   # circle: left hemisphere; square: right hemisphere (same width as the circle)
            a.scatter(*pos[q], s=D ** 2 if left else (0.9 * D) ** 2, marker="o" if left else "s", color=FAM[fam(net)], edgecolor="white", lw=0.6, zorder=2)
            a.text(pos[q][0], pos[q][1], ABB[net], ha="center", va="center_baseline", fontsize=7.0, color="white", fontweight="bold", zorder=3)
    y_top -= h + GAP
handles = [plt.Line2D([], [], marker="o", ls="", color=col, markersize=6, label=LEG[k]) for k, col in FAM.items()]
handles += [plt.Line2D([], [], marker="o", ls="", color="#6b7280", markersize=6, label="Circle: left hemisphere"), plt.Line2D([], [], marker="s", ls="", color="#6b7280", markersize=5.4, label="Square: right hemisphere")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.05 / H), columnspacing=1.6, handletextpad=0.2, labelspacing=0.5)
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600}), (".tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})): fig.savefig(OUT / f"Figure_2{ext}", **kw)
fig.savefig(ROOT / "results/hardware/fig_layouts.png", dpi=300); fig.savefig(ROOT / "results/hardware/fig_layouts.pdf")
print("figure 2:", round(W, 2), "x", round(H, 2), "in; node diameter", round(D, 1), "pt")
