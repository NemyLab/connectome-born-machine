"""After the pilot: circuits with no routing. Regions are placed on the processor's own lattice so that
strong anatomical connections fall on physical couplers; gates only on couplers. Control: the same lattice
with regions placed at random (identical circuit shape and gate count). Events, direct gates, test subjects.
Usage: r6_native.py <layout>; layouts: square34, heavyhex34, square100."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

LAY = sys.argv[1]; OUT = ROOT / "results/round6"; OUT.mkdir(exist_ok=True)
if LAY == "square34":
    atlas, n = "reduced", 34; lat = graphs.square_lattice_edges(6, 6); sites = 36
elif LAY == "square100":
    atlas, n = "full", 100; lat = graphs.square_lattice_edges(12, 10); sites = 120
else:
    from qiskit_ibm_runtime.fake_provider import FakeFez
    import networkx as nx
    G = nx.Graph(); G.add_edges_from(FakeFez().coupling_map.get_edges())
    centre = max(G.nodes, key=lambda v: sum(1 for _ in nx.single_source_shortest_path_length(G, v, cutoff=4)))
    ball = list(nx.single_source_shortest_path_length(G, centre))            # breadth-first order from a central qubit
    keep = ball[:36]; idx = {q: k for k, q in enumerate(keep)}
    lat = [(idx[a], idx[b]) for a, b in G.subgraph(keep).edges]; atlas, n, sites = "reduced", 34, 36
    json_keep = keep
W, _ = structural(atlas); sp = spins(atlas, 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n)
print(LAY, "sites", sites, "couplers", len(lat), flush=True)
rows = []
def run(name, site_of):
    region_at = -np.ones(sites, int); region_at[site_of] = np.arange(n)
    E = sorted({tuple(sorted((int(region_at[a]), int(region_at[b])))) for a, b in lat if region_at[a] >= 0 and region_at[b] >= 0})
    P, _ = fit_family(tr, E, "direct"); s = score(predict_iqp(P, te), te)
    np.savez(OUT / f"{LAY}_{name}.npz", theta=P[0], Theta=P[1], site_of=np.array(site_of), lattice=np.array(lat))
    rows.append(dict(layout=LAY, placement=name, gates=len(E), weight_on_couplers=float(sum(W[i, j] for i, j in E) / (W.sum() / 2)), **s))
    pd.DataFrame(rows).to_csv(OUT / f"{LAY}.csv", index=False); print(name, len(E), round(s["pair_explained"], 3), flush=True)
best = max((graphs.embed_in_lattice(W, lat, sites, sweeps=400, seed=s) for s in range(5)), key=lambda r: sum(W[i, j] for i, j in r[1]))
run("anatomy", best[0])
for s in range(1, 11):
    run(f"random_{s}", np.random.default_rng(100 + s).permutation(sites)[:n])
