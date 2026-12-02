"""Forecast for the hardware run (no hardware used): how independent bit-flip noise changes the comparison
of anatomical and rewired wiring. A flip probability q_i on qubit i scales the mean by (1 - 2 q_i) and the
connected pair correlation of i and j by (1 - 2 q_i)(1 - 2 q_j); this covers readout error exactly and is a
rough stand-in for gate error (q grows with the number of two-qubit gates a qubit takes part in)."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

n = 34; sp = spins("reduced", 1.5); te = Target(sp, data.TEST, n); iu = te.iu
rows = []
for cap in (3, 4, 6):
    preds = {}
    for g in ["anatomy"] + [f"rewired_{s}" for s in range(1, 11)]:
        a = np.load(ROOT / f"results/round4/angles_reduced_events_direct_cap{cap}_{g}.npz")
        m, M = fast.moments((a["theta"], a["Theta"], np.zeros((n, 0))), n_x=200000, seed=5); preds[g] = (M - np.outer(m, m))[iu]
    for q in (0.0, 0.01, 0.02, 0.05, 0.10):
        ex = {g: 1 - np.mean(((1 - 2 * q) ** 2 * c - te.conn[iu]) ** 2) / np.mean(te.conn[iu] ** 2) for g, c in preds.items()}
        rw = np.array([v for g, v in ex.items() if g != "anatomy"])
        rows.append(dict(cap=cap, flip=q, anatomy=ex["anatomy"], rewired_mean=rw.mean(), rewired_max=rw.max(), anatomy_better=int((ex["anatomy"] > rw).sum())))
t = pd.DataFrame(rows); t.to_csv(ROOT / "results/round4/noise_forecast.csv", index=False); print(t.round(3).to_string(index=False))
# shots needed: standard error of a connected correlation with N shots is about sqrt(var)/sqrt(N); gap between anatomy and best rewired in RMSE
