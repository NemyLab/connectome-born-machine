"""Statistics for the manuscript (classical; no hardware). Usage: r12_paper_stats.py bootstrap|null|classical|sensitivity"""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

MODE = sys.argv[1]; OUT = ROOT / "results/paper"; OUT.mkdir(exist_ok=True); HW = ROOT / "results/hardware"
SETS = {"aachen_34": (["main_aachen_34", "var_aachen_34"], "reduced", 34, "ibm_aachen_34"),
        "berlin_34": (["main_berlin_34"], "reduced", 34, "ibm_berlin_34"), "berlin_100": (["main_berlin_100"], "full", 100, "ibm_berlin_100")}
short = lambda cid: cid.split("_34_")[-1].split("_100_")[-1]
def cc(mean, second):                                  # correlation coefficients from spin means and raw second moments
    conn = second - np.outer(mean, mean); return conn / np.sqrt(np.outer(1 - mean ** 2, 1 - mean ** 2))
def angle_file(tag, name):
    f = ROOT / f"results/round7/{tag}_{name}.npz"
    return f if f.exists() else ROOT / f"results/round10/{tag}_{name}.npz"

if MODE == "bootstrap":
    rng = np.random.default_rng(0); B = 2000; rows = []; diffs = []
    for key, (dirs, atlas, n, tag) in SETS.items():
        sp = spins(atlas, 1.5)[data.TEST]; iu = np.triu_indices(n, 1)
        m_s = sp.mean(1, dtype=np.float64); S_s = np.stack([(x.astype(np.float32).T @ x.astype(np.float32)) / len(x) for x in sp])
        hw = {}
        for d in dirs:
            for c in json.load(open(HW / d / "submission.json"))["circuits"]:
                s = 1.0 - 2.0 * np.load(HW / d / "raw" / f"{c['id']}.npy").astype(np.float32)
                s = s[np.random.default_rng(7).permutation(len(s))]   # rows are stored grouped by bit string
                blocks = np.array_split(s, 20)
                hw[short(c["id"])] = (np.stack([b.mean(0) for b in blocks]), np.stack([(b.T @ b) / len(b) for b in blocks]))
        t_full = cc(m_s.mean(0), S_s.mean(0))[iu]
        def explained(mb, Sb, t):
            h = cc(mb.mean(0), Sb.mean(0))[iu]; return 1 - np.sum((h - t) ** 2) / np.sum(t ** 2)
        def penalty(mb, Sb):                             # shot-noise loss from the two halves of the blocks
            a = cc(mb[::2].mean(0), Sb[::2].mean(0))[iu]; b = cc(mb[1::2].mean(0), Sb[1::2].mean(0))[iu]
            return np.mean((a - b) ** 2) / 4 / np.mean(t_full ** 2)
        point = {k: explained(*v, t_full) + penalty(*v) for k, v in hw.items()}
        boot = {k: np.empty(B) for k in hw}
        for b in range(B):
            si = rng.integers(0, len(sp), len(sp)); t = cc(m_s[si].mean(0), S_s[si].mean(0))[iu]
            for k, (mb, Sb) in hw.items():
                bi = rng.integers(0, 20, 20); boot[k][b] = explained(mb[bi], Sb[bi], t) + penalty(mb, Sb)
        for k in hw:
            lo, hi = np.percentile(boot[k], [2.5, 97.5]); rows.append(dict(set=key, circuit=k, explained=point[k], lo=lo, hi=hi))
        rnd = [k for k in hw if k.startswith("random")]
        pairs = [("anatomy", "best random"), ("anatomy", "mean random")] + [(a, b) for a, b in (("anatomy", "proximity"), ("binned", "proximity"), ("raw_homotopic", "proximity"), ("raw_homotopic", "anatomy"), ("proximity", "mean random")) if a in hw and b.split()[0] in hw or b == "mean random" and a in hw]
        for a, b in pairs:
            if a not in hw: continue
            ref = np.max([boot[r] for r in rnd], 0) if b == "best random" else np.mean([boot[r] for r in rnd], 0) if b == "mean random" else boot[b]
            pref = max(point[r] for r in rnd) if b == "best random" else np.mean([point[r] for r in rnd]) if b == "mean random" else point[b]
            dlt = boot[a] - ref; lo, hi = np.percentile(dlt, [2.5, 97.5])
            diffs.append(dict(set=key, comparison=f"{a} - {b}", difference=point[a] - pref, lo=lo, hi=hi, share_of_resamples_positive=float((dlt > 0).mean())))
        print(key, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bootstrap_explained.csv", index=False); pd.DataFrame(diffs).to_csv(OUT / "bootstrap_differences.csv", index=False)
    pd.set_option("display.width", 200); print(pd.DataFrame(diffs).round(4).to_string(index=False))

elif MODE == "null":
    # explained share of a circuit is close to the share of the data's squared pair correlation on its couplers;
    # use that (on TRAINING subjects) for a large null of random placements and for the choice among placements
    rows = []; rng = np.random.default_rng(1)
    for key, (dirs, atlas, n, tag) in SETS.items():
        sp = spins(atlas, 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = tr.iu
        c2 = np.zeros((n, n)); c2[iu] = cc(tr.mean, tr.corr)[iu] ** 2; c2 = c2 + c2.T; tot = c2[iu].sum()
        a = np.load(angle_file(tag, "anatomy")); lay = a["layout"]; phys = sorted(set(lay.tolist())); idx = {q: k for k, q in enumerate(phys)}
        site = np.array([idx[int(q)] for q in lay]); lat = sorted({tuple(sorted((int(site[i]), int(site[j])))) for i, j in zip(*np.nonzero(np.triu(a["Theta"], 1)))})
        for f in ("random_1", "random_2", "random_3"):
            b = np.load(angle_file(tag, f)); sb = np.array([idx[int(q)] for q in b["layout"]])
            lat = sorted(set(lat) | {tuple(sorted((int(sb[i]), int(sb[j])))) for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1)))})
        la = np.array(lat)
        def share(site_of):
            reg = np.empty(n, int); reg[site_of] = np.arange(n); return c2[reg[la[:, 0]], reg[la[:, 1]]].sum() / tot
        null = np.array([share(rng.permutation(n)) for _ in range(100000)])
        names = ["anatomy"] + [f"random_{s}" for s in range(1, 11)] + (["proximity", "volume", "binned", "raw_homotopic"] if n == 34 else [])
        for nm in names:
            f = angle_file(tag, nm)
            if not f.exists(): continue
            b = np.load(f); sb = np.array([idx[int(q)] for q in b["layout"]]); sh = share(sb)
            pred = b["pred_conn"]; pm = b["pred_mean"]; pc = (pred / np.sqrt(np.outer(1 - pm ** 2, 1 - pm ** 2)))[iu]; tt = cc(te.mean, te.corr)[iu]
            rows.append(dict(set=key, circuit=nm, couplers=len(lat), share_on_couplers_train=sh, explained_pred_test=1 - np.sum((pc - tt) ** 2) / np.sum(tt ** 2),
                             null_mean=null.mean(), null_p95=np.quantile(null, 0.95), null_max=null.max(), p_value=(np.sum(null >= sh) + 1) / (len(null) + 1)))
        print(key, "done", flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT / "null_placements.csv", index=False)
    pd.set_option("display.width", 220); print(t[~t.circuit.str.startswith("random")].round(5).to_string(index=False))
    for key in SETS:
        x = t[t.set == key]; print(key, "correlation of coupler share (train) with predicted explained share (test) over circuits: %.3f" % np.corrcoef(x.share_on_couplers_train, x.explained_pred_test)[0, 1])

elif MODE == "classical":
    rows = []
    for key, (dirs, atlas, n, tag) in SETS.items():
        sp = spins(atlas, 1.5); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = tr.iu; tt = cc(te.mean, te.corr)[iu]
        thr_l, Rl = bl.fit_dichotomised_gaussian_general(tr.mean, tr.corr); Rn = bl.nearest_correlation(Rl)
        ex = lambda S: (lambda x: 1 - np.sum((cc(x.mean(0), (x.T @ x) / len(x))[iu] - tt) ** 2) / np.sum(tt ** 2))(S.astype(np.float32))
        rows.append(dict(set=key, circuit="(all pairs)", model="thresholded Gaussian, all pairs", explained=ex(bl.sample_dichotomised_gaussian(thr_l, Rn, 1000000, seed=1))))
        for nm in ["anatomy"] + (["proximity", "binned", "raw_homotopic"] if n == 34 else []):
            b = np.load(angle_file(tag, nm)); E = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(b["Theta"], 1)))]
            G = bl.sample_dichotomised_gaussian(thr_l, bl.fit_sparse_gaussian(Rn, graphs.adjacency(E, n)), 1000000, seed=1)
            pm, pcn = b["pred_mean"], b["pred_conn"]; pc = (pcn / np.sqrt(np.outer(1 - pm ** 2, 1 - pm ** 2)))[iu]
            rows.append(dict(set=key, circuit=nm, model="Gaussian graphical model on the same couplers", explained=ex(G)))
            rows.append(dict(set=key, circuit=nm, model="IQP circuit, no noise", explained=1 - np.sum((pc - tt) ** 2) / np.sum(tt ** 2)))
        print(key, "done", flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT / "classical_same_couplers.csv", index=False); print(t.round(4).to_string(index=False))

elif MODE == "sensitivity":
    rows = []; tag, n = "ibm_aachen_34", 34
    conds = [("z > 1.0", 1.0, True), ("z > 2.0", 2.0, True), ("z > 1.5, no global signal regression", 1.5, False), ("z > 1.5 (main)", 1.5, True)]
    names = ["anatomy", "proximity", "binned", "raw_homotopic", "random_1", "random_5", "random_6"]
    for label, thr, gsr in conds:
        sp = spins("reduced", thr, gsr); tr, te = Target(sp, data.TRAIN, n), Target(sp, data.TEST, n); iu = tr.iu; tt = cc(te.mean, te.corr)[iu]
        for nm in names:
            b = np.load(angle_file(tag, nm)); E = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.abs(np.triu(b["Theta"], 1)) > 0))]
            if label.endswith("(main)"):
                pm, pcn = b["pred_mean"], b["pred_conn"]
            else:
                P, _ = fit_family(tr, E, "direct"); pm, M = fast.moments(P, n_x=200000, seed=5); pcn = M - np.outer(pm, pm)
            pc = (pcn / np.sqrt(np.outer(1 - pm ** 2, 1 - pm ** 2)))[iu]
            rows.append(dict(condition=label, circuit=nm, active_share=float((1 - tr.mean.mean()) / 2), explained=1 - np.sum((pc - tt) ** 2) / np.sum(tt ** 2)))
            pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False); print(rows[-1], flush=True)
