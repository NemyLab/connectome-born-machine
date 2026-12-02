"""Edge sets for the two-qubit gates: structural connectome, nulls, and lattice embeddings."""
from __future__ import annotations

import numpy as np

IU = np.triu_indices(100, 1)


def consensus_weights(counts: np.ndarray) -> np.ndarray:
    """Group structural weight: mean over subjects of log(1 + streamline count)."""
    return np.log1p(counts).mean(0)


def top_edges(weight: np.ndarray, n_edges: int) -> list[tuple[int, int]]:
    n = weight.shape[0]
    iu = np.triu_indices(n, 1)
    order = np.argsort(-weight[iu], kind="stable")[:n_edges]
    return [(int(iu[0][k]), int(iu[1][k])) for k in order]


def adjacency(edges, n=100) -> np.ndarray:
    A = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        A[u, v] = A[v, u] = True
    return A


def rewire(edges, n_swaps_per_edge=20, seed=0, n=100) -> list[tuple[int, int]]:
    """Degree-preserving rewiring (Maslov-Sneppen double edge swaps)."""
    rng = np.random.default_rng(seed)
    E = [tuple(e) for e in edges]
    S = set(tuple(sorted(e)) for e in E)
    m = len(E)
    done = 0; tries = 0
    while done < n_swaps_per_edge * m and tries < 200 * n_swaps_per_edge * m:
        tries += 1
        i, j = rng.integers(m, size=2)
        if i == j:
            continue
        a, b = E[i]; c, d = E[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        e1, e2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if e1 in S or e2 in S:
            continue
        S.discard(tuple(sorted((a, b)))); S.discard(tuple(sorted((c, d))))
        S.add(e1); S.add(e2)
        E[i], E[j] = e1, e2
        done += 1
    return sorted(S)


def square_lattice_edges(rows=10, cols=10):
    idx = lambda r, c: r * cols + c
    E = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols: E.append((idx(r, c), idx(r, c + 1)))
            if r + 1 < rows: E.append((idx(r, c), idx(r + 1, c)))
    return E


def embed_in_lattice(weight: np.ndarray, lattice_edges, n_sites: int, sweeps=400, seed=0):
    """Assign regions to lattice sites to maximise the structural weight on lattice edges.

    Simulated annealing over swaps of site contents (sites beyond the number of
    regions stay empty). Returns site_of_region and the list of region pairs
    that end up on lattice edges.
    """
    rng = np.random.default_rng(seed)
    n = weight.shape[0]
    region_at = -np.ones(n_sites, dtype=int)
    region_at[rng.permutation(n_sites)[:n]] = np.arange(n)
    nb = [[] for _ in range(n_sites)]
    for a, b in lattice_edges:
        nb[a].append(b); nb[b].append(a)

    def local(site, reg, other_site=None):
        if reg < 0:
            return 0.0
        tot = 0.0
        for t in nb[site]:
            r2 = region_at[t]
            if r2 >= 0 and t != other_site:
                tot += weight[reg, r2]
        return tot

    T0 = weight.max()
    n_steps = sweeps * n_sites
    for step in range(n_steps):
        T = T0 * (1 - step / n_steps) * 0.3 + 1e-9
        a, b = rng.integers(n_sites, size=2)
        if a == b:
            continue
        ra, rb = region_at[a], region_at[b]
        adjacent = b in nb[a]
        old = local(a, ra, b if adjacent else None) + local(b, rb, a if adjacent else None)
        region_at[a], region_at[b] = rb, ra
        new = local(a, rb, b if adjacent else None) + local(b, ra, a if adjacent else None)
        if new < old and rng.random() >= np.exp((new - old) / T):
            region_at[a], region_at[b] = ra, rb
    site_of = np.zeros(n, dtype=int)
    for s, r in enumerate(region_at):
        if r >= 0:
            site_of[r] = s
    pairs = [tuple(sorted((int(region_at[a]), int(region_at[b])))) for a, b in lattice_edges
             if region_at[a] >= 0 and region_at[b] >= 0]
    return site_of, sorted(pairs)


def mean_lengths(lengths: np.ndarray) -> np.ndarray:
    """Group fibre length per pair: mean over the subjects in which the pair has streamlines."""
    k = (lengths > 0).sum(0)
    return np.where(k > 0, lengths.sum(0) / np.maximum(k, 1), np.nan)


def length_matched(edges, length: np.ndarray, n_bins=20, seed=0):
    """Random graph with the same number of edges and the same fibre-length profile:
    all pairs are cut into length bins, and each bin gets as many random pairs as the
    reference graph has in it. Degrees are not preserved."""
    rng = np.random.default_rng(seed)
    n = length.shape[0]; iu = np.triu_indices(n, 1)
    L = length[iu]
    cuts = np.quantile(np.array([length[u, v] for u, v in edges]), np.linspace(0, 1, n_bins + 1)[1:-1])
    b_all = np.searchsorted(cuts, L)
    b_ref = np.searchsorted(cuts, np.array([length[u, v] for u, v in edges]))
    out = []
    for b in range(n_bins):
        need = int((b_ref == b).sum()); pool = np.flatnonzero(b_all == b)
        for k in rng.choice(pool, size=need, replace=False):
            out.append((int(iu[0][k]), int(iu[1][k])))
    return sorted(out)


def shortest_edges(length: np.ndarray, n_edges: int):
    """The n_edges region pairs with the shortest fibre length."""
    return top_edges(-np.nan_to_num(length, nan=1e9), n_edges)


def length_corrected_weights(counts: np.ndarray, length: np.ndarray, kind: str, n_bins=20) -> np.ndarray:
    """Structural weights corrected for the loss of streamlines with distance.
    kind: 'raw'    - mean log(1 + count), as before;
          'volume' - mean log(1 + count * length / median length): each streamline weighted by its length;
          'binned' - raw weight standardised within bins of fibre length (z-score in each of n_bins
                     quantile bins), so a connection is strong relative to others of the same length."""
    n = counts.shape[1]; iu = np.triu_indices(n, 1)
    if kind == "raw":
        return consensus_weights(counts)
    if kind == "volume":
        W = np.log1p(counts * (length / np.nanmedian(length[iu]))[None]).mean(0); np.fill_diagonal(W, 0); return W
    if kind == "binned":
        W = consensus_weights(counts); w = W[iu]; L = length[iu]
        b = np.searchsorted(np.quantile(L, np.linspace(0, 1, n_bins + 1)[1:-1]), L)
        z = np.zeros_like(w)
        for k in range(n_bins):
            m = b == k; z[m] = (w[m] - w[m].mean()) / (w[m].std() + 1e-12)
        Z = np.full((n, n), -np.inf); Z[iu] = z; Z.T[iu] = z; return Z
    raise ValueError(kind)
