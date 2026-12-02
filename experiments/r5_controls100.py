"""Controls for the 100-qubit experiment: events, direct gates, strongest 3 % of connections (150),
ten degree-preserving rewirings and ten length-matched graphs. Usage: r5_controls100.py <part> <n_parts>. Resumable."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

part, n_parts = int(sys.argv[1]), int(sys.argv[2])
n = 100; W, L = structural("full"); E = graphs.top_edges(W, 150); OUT = ROOT / "results/round4/full3pc"; OUT.mkdir(exist_ok=True)
sp = spins("full", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n)
G = [("anatomy", E)] + [(f"rewired_{s}", graphs.rewire(E, seed=s)) for s in range(1, 11)] + [(f"length-matched_{s}", graphs.length_matched(E, L, seed=s)) for s in range(1, 11)]
for k, (g, edges) in enumerate(G):
    f = OUT / f"{g}.npz"
    if k % n_parts != part or f.exists(): continue
    P, _ = fit_family(tr, edges, "direct"); s = score(predict_iqp(P, te), te)
    np.savez(f, theta=P[0], Theta=P[1], explained=s["pair_explained"], pair_rmse=s["pair_rmse"], edges=np.array(edges))
    print(g, round(s["pair_explained"], 3), flush=True)
