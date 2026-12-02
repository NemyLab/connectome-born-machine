"""Aim 2 on ibm_aachen (34 areas): whole-pattern statistics of the hardware samples against the test data
and reference models. The measured readout error of the patch is applied to the references."""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *
from cbm.circuits import iqp_circuit, counts_to_spins
from qiskit_aer import AerSimulator

n = 34; D = ROOT / "results/hardware/main_aachen_34"; sub = json.load(open(D / "submission.json")); cal = np.load(D / "calibration.npz")
sp = spins("reduced", 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n)
Xte = sp[data.TEST].reshape(-1, n); Xtr = sp[data.TRAIN].reshape(-1, n)
rng = np.random.default_rng(0)
def readout(S, q):                                   # spins +1 = inactive (bit 0); flip 0->1 with p01, 1->0 with p10
    p01, p10 = cal["p01"][q], cal["p10"][q]; u = rng.random(S.shape)
    return np.where(S > 0, np.where(u < p01, -1, 1), np.where(u < p10, 1, -1)).astype(np.int8)
pt = np.bincount((Xte < 0).sum(1), minlength=n + 1) / len(Xte)
def stats(S, name):
    K = (S < 0).sum(1); pk = np.bincount(K, minlength=n + 1) / len(K)
    return dict(source=name, mean_K=K.mean(), var_K=K.var(), P_K0=(K == 0).mean(), P_K_ge5=(K >= 5).mean(), P_K_ge8=(K >= 8).mean(), tv_to_test=0.5 * np.abs(pk - pt).sum())
rows = [stats(Xte, "test data"), stats(Xtr, "training data")]
sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=64)
thr_l, Rl = bl.fit_dichotomised_gaussian_general(tr.mean, tr.corr); Rn = bl.nearest_correlation(Rl)
for c in sub["circuits"]:
    if not (c["id"].endswith("anatomy") or c["id"].endswith("random_5") or c["id"].endswith("random_6")): continue
    tag = c["id"].replace("dev_ibm_aachen_34_", ""); q = np.array(c["physical_qubits"])
    a = np.load(ROOT / f"results/round7/ibm_aachen_34_{tag}.npz")
    hw = (1 - 2 * np.load(D / "raw" / f"{c['id']}.npy").astype(np.int8))
    rows.append(stats(hw, f"{tag}: hardware"))
    res = sim.run(iqp_circuit(a["theta"], a["Theta"]), shots=200000, seed_simulator=1).result()
    S = counts_to_spins(res.get_counts(), n)
    rows.append(stats(S, f"{tag}: model, no noise")); rows.append(stats(readout(S, q), f"{tag}: model + measured readout error"))
    if tag == "anatomy":
        E = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(a["Theta"], 1)))]
        G = bl.sample_dichotomised_gaussian(thr_l, bl.fit_sparse_gaussian(Rn, graphs.adjacency(E, n)), 400000, seed=1)
        rows.append(stats(readout(G, q), "classical Gaussian on the same couplers + readout error"))
        rows.append(stats(readout(bl.sample_dichotomised_gaussian(thr_l, Rn, 400000, seed=1), q), "thresholded Gaussian, all pairs + readout error"))
        rows.append(stats(readout(np.where(rng.random((400000, n)) < (1 + tr.mean) / 2, 1, -1).astype(np.int8), q), "independent areas + readout error"))
        rows.append(stats(readout(Xte, q), "test data + readout error"))
t = pd.DataFrame(rows); t.to_csv(D / "aim2_table.csv", index=False)
pd.set_option("display.width", 200); print(t.round(4).to_string(index=False))
