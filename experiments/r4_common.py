"""Round 4: circuits with direct coupling between regions. Data, layouts and scoring."""
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm import baselines as bl, data, fast, graphs, representations as R  # noqa: E402

LABELS = [l.strip() for l in open(ROOT / "data/schaefer100_17networks_labels.txt")][:100]
GROUP_NAMES = sorted({(l.split("_")[1], l.split("_")[2]) for l in LABELS})          # (hemisphere, network): 34 groups
GROUP_OF = np.array([GROUP_NAMES.index((l.split("_")[1], l.split("_")[2])) for l in LABELS])
CACHE = ROOT / "data/round4"; CACHE.mkdir(exist_ok=True)


def spins(atlas: str, thr: float, gsr: bool = True) -> np.ndarray:
    """(200, 4800, n) int8, +1 = inactive, -1 = active (z > thr). atlas: 'full' (100) or 'reduced' (34:
    unweighted mean of the raw parcel signals of each network in each hemisphere, then the same
    detrending, global signal regression and z-scoring)."""
    f = CACHE / (f"spins_{atlas}_{thr}.npy" if gsr else f"spins_{atlas}_{thr}_nogsr.npy")
    if f.exists():
        return np.load(f)
    raw = [np.load(p, mmap_mode="r") for p in sorted(glob.glob(str(ROOT / "data/raw/bold_raw_*.npy")))]
    n = 100 if atlas == "full" else len(GROUP_NAMES)
    out = np.empty((200, 4800, n), np.int8)
    M = np.stack([(GROUP_OF == g) / (GROUP_OF == g).sum() for g in range(len(GROUP_NAMES))], 1)
    for s in range(200):
        for r in range(4):
            x = np.asarray(raw[s // 50][s % 50, r], dtype=np.float64)
            if atlas == "reduced":
                x = x @ M
            out[s, 1200 * r:1200 * (r + 1)] = np.where(R.preprocess(x, gsr=gsr) > thr, -1, 1)
    np.save(f, out)
    return out


def structural(atlas: str):
    counts, lengths = data.load_structural()
    W = graphs.consensus_weights(counts); L = graphs.mean_lengths(lengths)
    if atlas == "full":
        return W, L
    G = np.stack([(GROUP_OF == g).astype(float) for g in range(len(GROUP_NAMES))], 1)
    Wr = np.log1p(np.einsum("ig,sij,jh->sgh", G, counts, G)).mean(0); np.fill_diagonal(Wr, 0)
    return Wr, None


def capped_edges(W, cap):
    """Strongest edges first, skipping any that would give a region more than `cap` edges."""
    n = W.shape[0]; iu = np.triu_indices(n, 1); deg = np.zeros(n, int); E = []
    for k in np.argsort(-W[iu], kind="stable"):
        i, j = int(iu[0][k]), int(iu[1][k])
        if W[i, j] > 0 and deg[i] < cap and deg[j] < cap:
            E.append((i, j)); deg[i] += 1; deg[j] += 1
    return E


def layout(n, edges, family, n_global=0):
    """family: 'direct' (gate on each edge), 'ancilla' (one hidden qubit per edge, coupled to both ends),
    'both'. n_global extra hidden qubits coupled to every region."""
    A = graphs.adjacency(edges, n) if family in ("direct", "both") else np.zeros((n, n), bool)
    cols = []
    if family in ("ancilla", "both"):
        for i, j in edges:
            c = np.zeros(n, bool); c[[i, j]] = True; cols.append(c)
    cols += [np.ones(n, bool)] * n_global
    return A, (np.stack(cols, 1) if cols else np.zeros((n, 0), bool))


class Target:
    def __init__(self, sp, subjects, n):
        self.n = n; self.iu = np.triu_indices(n, 1)
        self.triples = data.random_sets(3, 2000, seed=12, n=n); self.quads = data.random_sets(4, 2000, seed=11, n=n)
        x = sp[subjects]
        self.mean, self.corr = data.pair_moments(x)
        flat = x.reshape(-1, n)
        self.c3 = data.set_correlators(flat, self.triples); self.c4 = data.set_correlators(flat, self.quads)
        self.conn = self.corr - np.outer(self.mean, self.mean)


def score(pred, te: Target):
    m, C, p3, p4 = pred; iu = te.iu
    conn = C - np.outer(m, m)
    e = float(np.sqrt(np.mean((conn[iu] - te.conn[iu]) ** 2)))
    return dict(mean_rmse=float(np.sqrt(np.mean((m - te.mean) ** 2))), pair_rmse=e,
                pair_explained=float(1 - e ** 2 / np.mean(te.conn[iu] ** 2)),
                pair_r=float(np.corrcoef(conn[iu], te.conn[iu])[0, 1]) if conn[iu].std() > 0 else 0.0,
                order3_rmse=float(np.sqrt(np.mean((p3 - te.c3) ** 2))), order4_rmse=float(np.sqrt(np.mean((p4 - te.c4) ** 2))))


def fit_iqp(tr: Target, mvv, mvh, starts=((0.05, 0), (0.15, 0)), steps=3000):
    best = None
    th0 = 0.5 * np.arccos(np.clip(tr.mean, -1, 1))
    for sc, sd in starts:
        P, _ = fast.fit(tr.mean, tr.corr, mvv, mvh, steps=steps, n_x=1024, lr=0.02, seed=sd, init_scale=sc, init_theta=th0)
        m, M = fast.moments(P, n_x=40000, seed=123)
        e = np.sqrt(np.mean(((M - np.outer(m, m)) - tr.conn)[tr.iu] ** 2)) + np.sqrt(np.mean((m - tr.mean) ** 2))
        if best is None or e < best[0]:
            best = (e, P, sc)
    return best[1], best[2]


def predict_iqp(P, t: Target, n_x=200000):
    m, M = fast.moments(P, n_x=n_x, seed=5)
    return m, M, fast.set_correlators(P, t.triples, n_x=n_x, seed=6), fast.set_correlators(P, t.quads, n_x=n_x, seed=7)


def predict_samples(S, t: Target):
    x = S.astype(np.float32)
    return x.mean(0), (x.T @ x) / len(x), data.set_correlators(S, t.triples), data.set_correlators(S, t.quads)


def analytic_start(tr: Target, edges, family, n_global=0):
    """Start for edge-ancilla circuits: an ancilla shared by i and j contributes
    sin(2 theta_i) sin(2 theta_j) sin(2 W_i) sin(2 W_j) to their connected correlation."""
    n = tr.n; mvv, mvh = layout(n, edges, family, n_global)
    th0 = 0.5 * np.arccos(np.clip(tr.mean, -1, 1)); s = np.sin(2 * th0)
    Wi = np.zeros(mvh.shape)
    for a, (i, j) in enumerate(edges):
        v = np.clip(tr.conn[i, j] / (s[i] * s[j]), -0.9, 0.9); w = 0.5 * np.arcsin(np.sqrt(abs(v)))
        Wi[i, a] = w; Wi[j, a] = w * np.sign(v)
    if n_global:
        Wi[:, len(edges):] = 0.05 * np.random.default_rng(0).normal(size=(n, n_global))
    return mvv, mvh, (th0, np.zeros((n, n)), Wi)


def fit_family(tr: Target, edges, family, n_global=0, steps=3000):
    """Best of two starts by training error. Ancilla families: analytic start and a random one."""
    n = tr.n; mvv, mvh = layout(n, edges, family, n_global)
    th0 = 0.5 * np.arccos(np.clip(tr.mean, -1, 1)); cands = []
    if family in ("ancilla", "both"):
        _, _, init = analytic_start(tr, edges, family, n_global)
        cands.append(fast.fit(tr.mean, tr.corr, mvv, mvh, steps=steps, n_x=1024, lr=0.01, init=init)[0])
        cands.append(fast.fit(tr.mean, tr.corr, mvv, mvh, steps=steps, n_x=1024, lr=0.02, seed=0, init_scale=0.15, init_theta=th0)[0])
    else:
        for sc in (0.05, 0.15):
            cands.append(fast.fit(tr.mean, tr.corr, mvv, mvh, steps=steps, n_x=1024, lr=0.02, seed=0, init_scale=sc, init_theta=th0)[0])
    errs = []
    for P in cands:
        m, M = fast.moments(P, n_x=40000, seed=123)
        errs.append(np.sqrt(np.mean(((M - np.outer(m, m)) - tr.conn)[tr.iu] ** 2)) + np.sqrt(np.mean((m - tr.mean) ** 2)))
    return cands[int(np.argmin(errs))], int(np.argmin(errs))
