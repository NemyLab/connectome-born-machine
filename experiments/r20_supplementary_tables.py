"""Supplementary Tables S1-S6 as one Excel file and CSV files (results/paper/supplement/).

Numbered in the order of first citation in the manuscript (1 December 2026):
S1 other outcome definitions, S2 random assignments and annealing runs, S3 all circuits,
S4 replication at 200 regions, S5 classical model on the same couplers, S6 sensitivity.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; HW = ROOT / "results/hardware"; OUT = ROOT / "results/paper/supplement"; OUT.mkdir(parents=True, exist_ok=True)
EXP = [("main_aachen_34", "ibm_aachen, 34 areas: guided versus random layouts"), ("var_aachen_34", "ibm_aachen, 34 areas: layout rules"), ("main_berlin_34", "ibm_berlin, 34 areas: guided versus random layouts and layout rules"), ("main_berlin_100", "ibm_berlin, 100 regions: guided versus random layouts"), ("rules_berlin_100", "ibm_berlin, 100 regions: layout rules")]
def rule(i):
    for k, v in (("random", "random"), ("proximity", "proximity"), ("volume", "count x length"), ("binned", "length-standardised count"), ("homotopic", "count with homotopic pairs"), ("anatomy", "streamline count"), ("raw_s", "streamline count")):
        if k in i: return v
s1, s2 = [], []
for d, name in EXP:
    t = pd.read_csv(HW / d / "aim1_table.csv"); sub = {c["id"]: c for c in json.load(open(HW / d / "submission.json"))["circuits"]}
    for _, r in t.iterrows():
        c = sub[r.id]
        s1.append({"Configuration and comparison": name, "Circuit": r.id, "Layout rule": rule(r.id), "Qubits": c["n"], "CZ gates": int(r.two_qubit_gates), "Two-qubit depth": c.get("two_qubit_depth"), "Shots": int(r.shots),
                   "Mean readout error": round(r.readout_error, 4), "Active share, hardware": round(r.active_share, 4), "Active share, trained": round(r.active_share_pred, 4),
                   "Explained share, hardware": round(r.r_explained + r.r_shot_noise_penalty, 4), "Explained share, noise-free prediction": round(r.r_explained_predicted, 4),
                   "Shot-noise correction": round(r.r_shot_noise_penalty, 4), "Correlation of pair statistics with prediction": round(r.r_corr_with_prediction, 3), "Physical qubits": " ".join(map(str, c["physical_qubits"]))})
        s2.append({"Configuration and comparison": name, "Circuit": r.id, "Explained share (correlation coefficients)": round(r.r_explained + r.r_shot_noise_penalty, 4), "Unnormalised covariances": round(r.explained_raw + r.shot_noise_penalty, 4),
                   "Unnormalised, readout-corrected": round(r.explained_readout_corrected + r.shot_noise_penalty, 4), "Unnormalised, noise-free prediction": round(r.explained_predicted, 4)})
P = ROOT / "results/paper"; ren = {"aachen_34": "ibm_aachen, 34 areas", "berlin_34": "ibm_berlin, 34 areas", "berlin_100": "ibm_berlin, 100 regions", "ibm_aachen_34": "ibm_aachen, 34 areas", "ibm_berlin_34": "ibm_berlin, 34 areas", "ibm_berlin_100": "ibm_berlin, 100 regions"}
lay = {"anatomy": "streamline count", "raw": "streamline count", "proximity": "proximity", "binned": "length-standardised count", "volume": "count x length", "raw_homotopic": "count with homotopic pairs", "raw + homotopic": "count with homotopic pairs", "(all pairs)": "(all pairs)"}
s3 = pd.read_csv(P / "classical_same_couplers.csv"); s3["set"] = s3.set.map(ren); s3["circuit"] = s3.circuit.map(lambda x: lay.get(x, x)); s3 = s3.pivot_table(index=["set", "circuit"], columns="model", values="explained").round(4).reset_index()
s4 = pd.read_csv(P / "sensitivity.csv"); s4["circuit"] = s4.circuit.map(lambda x: lay.get(x, x)); s4 = s4.round(4)
s5 = pd.read_csv(P / "null_placements.csv"); s5["set"] = s5.set.map(ren); s5["circuit"] = s5.circuit.map(lambda x: lay.get(x, x)); s5 = s5.round(5)
sd = pd.read_csv(P / "search_distribution.csv"); sd["set"] = sd.set.map(ren); sd["weighting"] = sd.weighting.map(lambda x: lay.get(x, x)); sd = sd.round(4)
r = ROOT / "results/replication200"; a = pd.read_csv(r / "search_distribution_200.csv").round(4); a.insert(0, "part", "coupler share, 20 searches"); b = pd.read_csv(r / "comparisons_200.csv").round(4); b.insert(0, "part", "difference of means, 95 % interval"); c = pd.read_csv(r / "iqp_fits_200.csv").round(4); c.insert(0, "part", "trained circuits, noise-free")
sheets = {"S1 other outcome definitions": pd.DataFrame(s2), "S2a random assignments": s5, "S2b annealing runs": sd, "S3 circuits": pd.DataFrame(s1), "S4a replication annealing runs": a, "S4b replication comparisons": b, "S4c replication circuits": c, "S5 classical same couplers": s3, "S6 sensitivity": s4}
for old in OUT.glob("S*.csv"): old.unlink()
with pd.ExcelWriter(OUT / "supplementary_tables.xlsx") as w:
    for k, v in sheets.items():
        v.to_excel(w, sheet_name=k[:31], index=False); v.to_csv(OUT / (k.split()[0] + ".csv"), index=False)
print({k: v.shape for k, v in sheets.items()})
