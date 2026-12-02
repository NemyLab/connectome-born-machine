"""Post-hoc (not in the plan): refit the all-pairs circuit with the pilot's settings.

The prespecified settings (means weighted 5:1, small random start) left the
all-pairs circuit stuck at zero correlations. The pilot settings (no extra
weight on the means, 1,500 steps) had trained it successfully, so they are
used here to give this circuit family its best case.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm import data
from cbm.iqp import IQPModel, estimate, train

n = 100
iu = np.triu_indices(n, 1); pairs = np.stack(iu, axis=1)
quads = data.random_sets(4, 2000, seed=11)
train_sp = data.load_spins(data.TRAIN); m_tr, C_tr = data.pair_moments(train_sp); del train_sp
test_sp = data.load_spins(data.TEST)
t2 = data.set_correlators_per_subject(test_sp, pairs); t4 = data.set_correlators_per_subject(test_sp, quads); del test_sp
boot = np.random.default_rng(99).integers(0, len(t2), size=(1000, len(t2)))
sets = [(i,) for i in range(n)] + [tuple(p) for p in pairs.tolist()]
target = np.concatenate([m_tr, C_tr[iu]])
model = IQPModel(n, n, [(i,) for i in range(n)] + [tuple(p) for p in pairs.tolist()])
t0 = time.time()
theta, hist = train(model, sets, target, steps=1500, batch=1024, n_x=512, lr=0.03, seed=0, verbose=True)
p1 = estimate(model, theta, sets[:n], n_x=20000, seed=5)
p2 = estimate(model, theta, sets[n:], n_x=20000, seed=6, chunk=500)
p4 = estimate(model, theta, [tuple(q) for q in quads.tolist()], n_x=20000, seed=7, chunk=250)
row = dict(family="iqp", model="all pairs (post hoc, pilot settings)", pair_gates=4950,
           mean_rmse=float(np.sqrt(np.mean((p1 - m_tr) ** 2))), final_loss=hist[-1][1], seconds=round(time.time() - t0))
for name, pred, tgt in (("pair", p2, t2), ("order4", p4, t4)):
    row[f"{name}_rmse"] = float(np.sqrt(np.mean((pred - tgt.mean(0)) ** 2)))
    bs = [np.sqrt(np.mean((pred - tgt[b].mean(0)) ** 2)) for b in boot]
    row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(bs, [2.5, 97.5])
    row[f"{name}_corr"] = float(np.corrcoef(pred, tgt.mean(0))[0, 1])
pd.DataFrame([row]).to_csv(ROOT / "results" / "check_iqp_posthoc.csv", index=False)
print(row)
