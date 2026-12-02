"""Routing-free circuits on a patch of a real processor. The patch is chosen from the processor's map and
calibration data (results/hardware/backend_<name>.json): couplers with two-qubit error above 3 % and qubits
with readout error above 5 % or single-qubit gate error above 1 % are excluded. Regions are placed on the patch so that strong anatomical
connections fall on couplers; controls are random placements on the same patch (same qubits, same gates).
Usage: r7_device_native.py <backend> <n>   (n = 34 or 100). Events, direct gates."""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import networkx as nx
import pandas as pd
from r4_common import *

BACK, n = sys.argv[1], int(sys.argv[2]); atlas = "reduced" if n == 34 else "full"
OUT = ROOT / "results/round7"; OUT.mkdir(exist_ok=True); tag = f"{BACK}_{n}"
d = json.load(open(ROOT / f"results/hardware/backend_{BACK}.json"))
ro = np.array([x if x is not None else 1.0 for x in d["readout_error"]])
err = {}
for a, b, e in d["couplers"]:
    k = tuple(sorted((a, b))); err[k] = max(err.get(k, 0.0), 1.0 if e is None else e)
sx = np.array([x if x is not None else 1.0 for x in d["sx_error"]])      # single-qubit gate error; a few qubits report 1.0
G = nx.Graph(); G.add_nodes_from(q for q in range(d["num_qubits"]) if ro[q] <= 0.05 and sx[q] <= 0.01)
G.add_edges_from(k for k, e in err.items() if e <= 0.03 and k[0] in G and k[1] in G)
# patch: grow from every start qubit, each time adding the frontier qubit with most couplers into the patch
# (ties: lowest error); keep the patch with most internal couplers, then lowest summed error
def grow(start):
    S = {start}
    while len(S) < n:
        front = {v for u in S for v in G[u]} - S
        if not front: return None
        def key(v):
            es = [err[tuple(sorted((v, u)))] for u in G[v] if u in S]
            return (-len(es), np.mean(es) + ro[v])
        S.add(min(front, key=key))
    return S
best = None
for s in G.nodes:
    S = grow(s)
    if S is None: continue
    E = list(G.subgraph(S).edges); cost = sum(err[tuple(sorted(e))] for e in E) * 2 + ro[list(S)].sum()
    if best is None or (-len(E), cost) < best[0]: best = ((-len(E), cost), sorted(S), E)
phys = best[1]; idx = {q: k for k, q in enumerate(phys)}; lat = [(idx[a], idx[b]) for a, b in best[2]]
print(tag, "patch couplers", len(lat), "| mean 2q error %.4f | mean readout error %.4f" % (np.mean([err[tuple(sorted(e))] for e in best[2]]), ro[phys].mean()), flush=True)
W, _ = structural(atlas); sp = spins(atlas, 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n)
rows = []
def run(name, site_of):
    region_at = np.empty(n, int); region_at[site_of] = np.arange(n)
    E = sorted({tuple(sorted((int(region_at[a]), int(region_at[b])))) for a, b in lat})
    P, _ = fit_family(tr, E, "direct"); s = score(predict_iqp(P, te), te)
    m, M = fast.moments(P, n_x=400000, seed=5)
    np.savez(OUT / f"{tag}_{name}.npz", theta=P[0], Theta=P[1], layout=np.array([phys[k] for k in site_of]), pred_mean=m, pred_conn=M - np.outer(m, m))
    rows.append(dict(backend=BACK, n=n, placement=name, gates=len(E), weight_on_couplers=float(sum(W[i, j] for i, j in E) / (W.sum() / 2)), **s))
    pd.DataFrame(rows).to_csv(OUT / f"{tag}.csv", index=False); print(name, len(E), round(s["pair_explained"], 3), flush=True)
emb = max((graphs.embed_in_lattice(W, lat, n, sweeps=400, seed=s) for s in range(5)), key=lambda r: sum(W[i, j] for i, j in r[1]))
run("anatomy", emb[0])
for s in range(1, 11):
    run(f"random_{s}", np.random.default_rng(100 + s).permutation(n))
