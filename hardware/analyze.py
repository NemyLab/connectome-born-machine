#!/usr/bin/env python3
"""Aim 1 from collected hardware (or dry-run) results: agreement with the classical prediction and the
comparison of anatomical and control wiring. Needs numpy and pandas only.

    python hardware/analyze.py --dir results/hardware/pilot_ibm_aachen_fractional
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("--dir", type=Path, required=True); args = p.parse_args()
sub = json.load(open(args.dir / "submission.json")); cal = np.load(args.dir / "calibration.npz")
rows = []
for c in sub["circuits"]:
    cid, n = c["id"], c["n"]; iu = np.triu_indices(n, 1)
    bits = np.load(args.dir / "raw" / f"{cid}.npy").astype(np.float32)
    s = 1.0 - 2.0 * bits; m = s.mean(0); conn = (s.T @ s) / len(s) - np.outer(m, m)
    q = np.array(c["physical_qubits"]); p01, p10 = cal["p01"][q], cal["p10"][q]
    a, b = p10 - p01, 1.0 - p01 - p10                       # measured spin = a + b * true spin, on average
    m_c = (m - a) / b; conn_c = conn / np.outer(b, b)
    pred = np.load(ROOT / "hardware/predictions" / f"{cid}.npz"); tgt = np.load(ROOT / "hardware/predictions" / f"target_{n}.npz")
    var_t = np.mean(tgt["conn"][iu] ** 2)
    # sampling variance of an estimated connected correlation is about (1 - m_i^2)(1 - m_j^2) / shots; it lowers the explained share
    noise = np.mean(np.outer(1 - m ** 2, 1 - m ** 2)[iu]) / len(s)
    ex = lambda x: float(1 - np.mean((x[iu] - tgt["conn"][iu]) ** 2) / var_t)
    # the same in correlation coefficients (connected correlation divided by the two standard deviations), which
    # does not change when noise shifts the activity rates
    cc = lambda mean, co: (co / np.sqrt(np.outer(1 - mean ** 2, 1 - mean ** 2)))[iu]
    ct = cc(tgt["mean"], tgt["conn"]); exr = lambda x: float(1 - np.mean((x - ct) ** 2) / np.mean(ct ** 2))
    # split-half estimate of the shot noise; rows are stored grouped by bit string, so the halves must be drawn at
    # random (mean over 20 seeded random splits), not taken as the first and second half of the file
    half = len(s) // 2; nr = []
    for k in range(20):
        perm = np.random.default_rng(k).permutation(len(s)); e2 = []
        for part in (s[perm[:half]], s[perm[half:]]):
            mp = part.mean(0); e2.append(cc(mp, (part.T @ part) / len(part) - np.outer(mp, mp)))
        nr.append(np.mean((e2[0] - e2[1]) ** 2) / 4 / np.mean(ct ** 2))
    noise_r = float(np.mean(nr))
    rows.append(dict(id=cid, shots=len(s), two_qubit_gates=c["two_qubit_gates"], readout_error=float(np.mean(p01 + p10) / 2),
                     active_share=float((1 - m.mean()) / 2), active_share_pred=float((1 - pred["mean"].mean()) / 2), active_share_corrected=float((1 - m_c.mean()) / 2),
                     corr_with_prediction=float(np.corrcoef(conn[iu], pred["conn"][iu])[0, 1]), slope_vs_prediction=float(np.polyfit(pred["conn"][iu], conn[iu], 1)[0]),
                     rmse_vs_prediction=float(np.sqrt(np.mean((conn - pred["conn"])[iu] ** 2))),
                     explained_raw=ex(conn), explained_readout_corrected=ex(conn_c), explained_predicted=ex(pred["conn"]),
                     shot_noise_penalty=float(noise / var_t),
                     r_explained=exr(cc(m, conn)), r_explained_predicted=exr(cc(pred["mean"], pred["conn"])), r_shot_noise_penalty=noise_r,
                     r_corr_with_prediction=float(np.corrcoef(cc(m, conn), cc(pred["mean"], pred["conn"]))[0, 1]),
                     r_slope_vs_prediction=float(np.polyfit(cc(pred["mean"], pred["conn"]), cc(m, conn), 1)[0])))
t = pd.DataFrame(rows); t.to_csv(args.dir / "aim1_table.csv", index=False)
pd.set_option("display.width", 220); print(t.round(4).to_string(index=False))
t["family"] = t.id.str.replace(r"_(anatomy|rewired_\d+|length-matched_\d+|random_\d+)$", "", regex=True)
for fam, g in t.groupby("family"):
    an = g[g.id.str.endswith("anatomy")]
    if len(an) and len(g) > 1:
        for col in ("explained_raw", "explained_readout_corrected", "r_explained"):
            for kind in ("rewired", "length-matched", "random"):
                c = g[g.id.str.contains(kind)][col].values
                if len(c):
                    print(f"{fam} {col}: anatomy {float(an[col].iloc[0]):.3f}; {kind} {c.min():.3f}-{c.max():.3f}; anatomy better than {(float(an[col].iloc[0]) > c).sum()}/{len(c)}")
