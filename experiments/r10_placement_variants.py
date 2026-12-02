"""Questions after the main runs (classical; no hardware):
(1) are directly coupled pairs modelled, (2) what about long connections that tractography under-counts but
that are functionally strong (homotopic pairs), (3) is the anatomical placement better than a placement by
spatial proximity alone. Usage: r10_placement_variants.py <backend> <n>"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

BACK, n = sys.argv[1], int(sys.argv[2]); tag = f"{BACK}_{n}"; atlas = "reduced" if n == 34 else "full"
R7 = ROOT / "results/round7"; OUT = ROOT / "results/round10"; OUT.mkdir(exist_ok=True)
counts, lengths = data.load_structural(); L100 = graphs.mean_lengths(lengths)
if atlas == "reduced":
    G = np.stack([(GROUP_OF == g).astype(float) for g in range(len(GROUP_NAMES))], 1)
    cnt = np.einsum("ig,sij,jh->sgh", G, counts, G)
    for k in range(len(cnt)): np.fill_diagonal(cnt[k], 0)
    cbar = counts.mean(0); num = G.T @ (cbar * np.nan_to_num(L100)) @ G; den = G.T @ cbar @ G
    L = np.where(den > 0, num / np.maximum(den, 1e-12), (G.T @ np.nan_to_num(L100) @ G) / np.outer(G.sum(0), G.sum(0)))
    homot = [(i, j) for i in range(n) for j in range(i + 1, n) if GROUP_NAMES[i][1] == GROUP_NAMES[j][1]]
else:
    cnt, L = counts, L100
    key = lambda l: l.split("_", 2)[2]                       # label without hemisphere
    homot = [(i, j) for i in range(n) for j in range(i + 1, n) if key(LABELS[i]) == key(LABELS[j])]
W = {k: graphs.length_corrected_weights(cnt, L, k) for k in ("raw", "volume", "binned")}
W["binned"] = np.where(np.isfinite(W["binned"]), W["binned"], W["binned"][np.isfinite(W["binned"])].min())
W["proximity"] = -L + L.max(); np.fill_diagonal(W["proximity"], 0)
Wh = W["raw"].copy()
for i, j in homot: Wh[i, j] = Wh[j, i] = W["raw"].max() * 2
W["raw + homotopic pairs"] = Wh
a = np.load(R7 / f"{tag}_anatomy.npz"); lay = a["layout"]; phys = sorted(set(lay.tolist())); idx = {q: k for k, q in enumerate(phys)}
lat = set()
for f in ("anatomy", "random_1", "random_2"):
    b = np.load(R7 / f"{tag}_{f}.npz")
    for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1))):
        lat.add(tuple(sorted((idx[int(b["layout"][i])], idx[int(b["layout"][j])]))))
lat = sorted(lat)
sp = spins(atlas, 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = te.iu
H = np.zeros((n, n), bool)
for i, j in homot: H[i, j] = H[j, i] = True
tot = np.sum(te.conn[iu] ** 2)
print(tag, "couplers", len(lat), "| homotopic pairs", len(homot), "carry %.1f %% of the squared pair correlation of the data (they are %.1f %% of the pairs); median fibre length homotopic %.0f mm, all pairs %.0f mm"
      % (100 * np.sum(te.conn[iu][H[iu]] ** 2) / tot, 100 * H[iu].mean(), np.median(L[iu][H[iu]]), np.median(L[iu])), flush=True)
rows = []
for name, w in W.items():
    emb = max((graphs.embed_in_lattice(w, lat, n, sweeps=400, seed=s) for s in range(5)), key=lambda r: sum(w[i, j] for i, j in r[1]))
    E = emb[1]; P, _ = fit_family(tr, E, "direct"); pred = predict_iqp(P, te); s = score(pred, te)
    slug = name.replace(" + homotopic pairs", "_homotopic").replace(" ", "_")
    m4, M4 = fast.moments(P, n_x=400000, seed=5)
    np.savez(OUT / f"{tag}_{slug}.npz", theta=P[0], Theta=P[1], layout=np.array([phys[k] for k in emb[0]]), pred_mean=m4, pred_conn=M4 - np.outer(m4, m4))
    conn = (pred[1] - np.outer(pred[0], pred[0]))[iu]; on = graphs.adjacency(E, n)[iu]
    rows.append(dict(set=tag, placement=name, explained=s["pair_explained"], median_length_on_couplers=float(np.median([L[i, j] for i, j in E])),
                     homotopic_on_couplers=int(sum(1 for e in E if H[e])), share_of_data_corr_on_couplers=float(np.sum(te.conn[iu][on] ** 2) / tot),
                     r_model_data_coupled_pairs=float(np.corrcoef(conn[on], te.conn[iu][on])[0, 1]), slope_coupled=float(np.polyfit(te.conn[iu][on], conn[on], 1)[0]),
                     r_model_data_other_pairs=float(np.corrcoef(conn[~on], te.conn[iu][~on])[0, 1]),
                     explained_homotopic=float(1 - np.sum((conn - te.conn[iu])[H[iu]] ** 2) / np.sum(te.conn[iu][H[iu]] ** 2))))
    pd.DataFrame(rows).to_csv(OUT / f"{tag}.csv", index=False); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
