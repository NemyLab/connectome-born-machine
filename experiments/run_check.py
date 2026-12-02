"""First classical check. Usage: run_check.py classical|iqp"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm import baselines as bl, data, graphs
from cbm.iqp import IQPModel, estimate, train

RES = ROOT / "results"; RES.mkdir(exist_ok=True)
MODE = sys.argv[1]
n = 100
iu = np.triu_indices(n, 1)
pairs = np.stack(iu, axis=1)
quads = data.random_sets(4, 2000, seed=11)

train_sp = data.load_spins(data.TRAIN)
m_tr, C_tr = data.pair_moments(train_sp)
Xtr = train_sp.reshape(-1, n)
test_sp = data.load_spins(data.TEST)
t2 = data.set_correlators_per_subject(test_sp, pairs)      # (60, 4950)
t4 = data.set_correlators_per_subject(test_sp, quads)      # (60, 2000)
tr4 = data.set_correlators(Xtr, quads)
del test_sp
boot = np.random.default_rng(99).integers(0, len(t2), size=(1000, len(t2)))


def score(pred2, pred4):
    out = {}
    for name, pred, tgt in (("pair", pred2, t2), ("order4", pred4, t4)):
        rm = np.sqrt(np.mean((pred - tgt.mean(0)) ** 2))
        bs = np.array([np.sqrt(np.mean((pred - tgt[b].mean(0)) ** 2)) for b in boot])
        out[f"{name}_rmse"] = rm
        out[f"{name}_lo"], out[f"{name}_hi"] = np.percentile(bs, [2.5, 97.5])
        out[f"{name}_corr"] = np.corrcoef(pred, tgt.mean(0))[0, 1] if pred.std() > 0 else 0.0
    return out


rows = []
def add(family, name, pred2, pred4, **extra):
    r = dict(family=family, model=name, **score(pred2, pred4), **extra)
    rows.append(r)
    print(f"{family:9s} {name:28s} pair {r['pair_rmse']:.4f}  order4 {r['order4_rmse']:.4f}  {extra}", flush=True)
    pd.DataFrame(rows).to_csv(RES / f"check_{MODE}.csv", index=False)


def from_samples(S):
    c = (S.astype(np.float32).T @ S.astype(np.float32)) / len(S)
    return c[iu], data.set_correlators(S, quads), float((S < 0).sum(1).std())


if MODE == "classical":
    rng = np.random.default_rng(0)
    add("data", "training data (noise floor)", C_tr[iu], tr4, sd_active=float((Xtr < 0).sum(1).std()))
    add("classical", "predict zero", np.zeros(len(pairs)), np.zeros(len(quads)))
    S = np.where(rng.random((200000, n)) < (1 + m_tr) / 2, 1, -1).astype(np.int8)
    p2, p4, k = from_samples(S); add("classical", "independent regions", p2, p4, sd_active=k)
    thr, R = bl.fit_dichotomised_gaussian(m_tr, C_tr)
    p2, p4, k = from_samples(bl.sample_dichotomised_gaussian(thr, R, 400000, seed=1)); add("classical", "dichotomised Gaussian", p2, p4, sd_active=k)
    t0 = time.time(); h, J = bl.fit_ising_pl(Xtr, steps=3000, seed=0)
    init = Xtr[rng.choice(len(Xtr), 8000, replace=False)]
    p2, p4, k = from_samples(bl.sample_ising(h, J, init, n_sweeps=500, seed=2)); add("classical", "Ising, pseudo-likelihood", p2, p4, sd_active=k, seconds=round(time.time() - t0))
    t0 = time.time(); rbm = bl.fit_rbm(Xtr[rng.choice(len(Xtr), 200000, replace=False)], n_hidden=64, n_iter=15)
    p2, p4, k = from_samples(bl.sample_rbm(rbm, init, n_steps=500)); add("classical", "RBM, 64 hidden units", p2, p4, sd_active=k, seconds=round(time.time() - t0))

if MODE == "iqp":
    counts, _ = data.load_structural()
    W = graphs.consensus_weights(counts)
    sets = [(i,) for i in range(n)] + [tuple(p) for p in pairs.tolist()]
    target = np.concatenate([m_tr, C_tr[iu]])
    qsets = [tuple(q) for q in quads.tolist()]
    hub = [(i, n) for i in range(n)]
    sc10 = graphs.top_edges(W, 495)
    _, lat = graphs.embed_in_lattice(W, graphs.square_lattice_edges(12, 10), 120, sweeps=300, seed=0)
    configs = [("hub only", hub, 1), ("structural 10% + hub", sc10 + hub, 1)]
    configs += [(f"rewired {s} + hub", graphs.rewire(sc10, seed=s) + hub, 1) for s in range(1, 11)]
    configs += [("lattice 12x10 + hub", lat + hub, 1), ("all pairs", [tuple(p) for p in pairs.tolist()], 0)]
    thetas = {}
    for name, edges, hidden in configs:
        dense = name == "all pairs"
        model = IQPModel(n + hidden, n, [(i,) for i in range(n + hidden)] + list(edges))
        t0 = time.time()
        theta, hist = train(model, sets, target, steps=3000, batch=1024, n_x=512, lr=0.03, seed=0, verbose=False,
                            n_always=n, always_weight=5.0,
                            init_scale=0.05 if dense else 0.3, init_singles=None if dense else np.pi / 4)
        p1 = estimate(model, theta, sets[:n], n_x=20000, seed=5)
        p2 = estimate(model, theta, sets[n:], n_x=20000, seed=6, chunk=500 if dense else 2000)
        p4 = estimate(model, theta, qsets, n_x=20000, seed=7, chunk=250 if dense else 2000)
        thetas[name] = theta.tolist()
        add("iqp", name, p2, p4, pair_gates=len(edges), mean_rmse=float(np.sqrt(np.mean((p1 - m_tr) ** 2))),
            final_loss=hist[-1][1], seconds=round(time.time() - t0))
        json.dump(thetas, open(RES / "check_iqp_angles.json", "w"))
