"""Shared pieces of round 2: targets, evaluation sets, scoring, circuit layouts."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm import baselines as bl, data, fast, graphs  # noqa: E402

n = 100
iu = np.triu_indices(n, 1)
pairs = np.stack(iu, axis=1)
triples = data.random_sets(3, 2000, seed=12)
quads = data.random_sets(4, 2000, seed=11)          # same sets as round 1


def targets(subjects, gsr):
    sp = data.load_spins(subjects, gsr=gsr)
    m, C = data.pair_moments(sp)
    per3 = data.set_correlators_per_subject(sp, triples)
    per4 = data.set_correlators_per_subject(sp, quads)
    x = sp.reshape(-1, n)
    return dict(mean=m, corr=C, c3=per3.mean(0), c4=per4.mean(0), sd_active=float((x < 0).sum(1).std()), spins=sp)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def score(pred_mean, pred_corr, pred3, pred4, tgt):
    return dict(mean_rmse=rmse(pred_mean, tgt["mean"]), pair_rmse=rmse(pred_corr[iu], tgt["corr"][iu]),
                pair_r=float(np.corrcoef(pred_corr[iu], tgt["corr"][iu])[0, 1]) if pred_corr[iu].std() > 0 else 0.0,
                order3_rmse=rmse(pred3, tgt["c3"]), order4_rmse=rmse(pred4, tgt["c4"]))


def from_samples(S):
    x = S.astype(np.float32)
    return x.mean(0), (x.T @ x) / len(x), data.set_correlators(S, triples), data.set_correlators(S, quads)


def from_iqp(params, n_x=200000):
    m, M = fast.moments(params, n_x=n_x, seed=5)
    return m, M, fast.set_correlators(params, triples, n_x=n_x, seed=6), fast.set_correlators(params, quads, n_x=n_x, seed=7)


def modules(corr, K):
    """K functional modules: Ward clustering of regions on their correlation profiles."""
    from scipy.cluster.hierarchy import fcluster, linkage
    return fcluster(linkage(corr, "ward"), K, "maxclust") - 1


def hidden_mask(kind, corr=None):
    """Visible-hidden coupling mask. kind: ('global', H) or ('modules', K) or None."""
    if kind is None:
        return np.zeros((n, 0), bool)
    if kind[0] == "global":
        return np.ones((n, kind[1]), bool)
    lab = modules(corr, kind[1])
    return lab[:, None] == np.arange(kind[1])[None, :]


def lattice_native(W, rows=12, cols=10, seed=0):
    """Hardware-native layout on a rows x cols square lattice: the 100 regions are placed by
    simulated annealing so that strong structural connections fall on lattice edges; the
    remaining sites hold hidden qubits. Gates only on lattice edges.
    Returns the visible-visible mask, the visible-hidden mask and site_of_region."""
    lat = graphs.square_lattice_edges(rows, cols)
    site_of, vv = graphs.embed_in_lattice(W, lat, rows * cols, sweeps=300, seed=seed)
    region_at = -np.ones(rows * cols, int); region_at[site_of] = np.arange(n)
    hid_sites = np.flatnonzero(region_at < 0); hid_index = {s: k for k, s in enumerate(hid_sites)}
    mvh = np.zeros((n, len(hid_sites)), bool)
    for a, b in lat:
        ra, rb = region_at[a], region_at[b]
        if ra >= 0 and rb < 0: mvh[ra, hid_index[b]] = True
        if rb >= 0 and ra < 0: mvh[rb, hid_index[a]] = True
    return graphs.adjacency(vv), mvh, site_of
