"""Endpoints of the hardware run on layout rules at 100 regions."""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r4_common import *

D = ROOT / "results/hardware/rules_berlin_100"; n = 100; iu = np.triu_indices(n, 1); rng = np.random.default_rng(0); B = 2000
cc = lambda mean, second: ((second - np.outer(mean, mean)) / np.sqrt(np.outer(1 - mean ** 2, 1 - mean ** 2)))[iu]
sp = spins("full", 1.5)[data.TEST]; m_s = sp.mean(1, dtype=np.float64); S_s = np.stack([(x.astype(np.float32).T @ x.astype(np.float32)) / len(x) for x in sp])
t_full = cc(m_s.mean(0), S_s.mean(0)); hw = {}
for c in json.load(open(D / "submission.json"))["circuits"]:
    s = 1.0 - 2.0 * np.load(D / "raw" / f"{c['id']}.npy").astype(np.float32); s = s[np.random.default_rng(7).permutation(len(s))]
    bl_ = np.array_split(s, 20); hw[c["id"].split("_100_")[-1]] = (np.stack([b.mean(0) for b in bl_]), np.stack([(b.T @ b) / len(b) for b in bl_]))
ex = lambda mb, Sb, t: 1 - np.sum((cc(mb.mean(0), Sb.mean(0)) - t) ** 2) / np.sum(t ** 2)
pen = lambda mb, Sb: np.mean((cc(mb[::2].mean(0), Sb[::2].mean(0)) - cc(mb[1::2].mean(0), Sb[1::2].mean(0))) ** 2) / 4 / np.mean(t_full ** 2)
point = {k: ex(*v, t_full) + pen(*v) for k, v in hw.items()}; boot = {k: np.empty(B) for k in hw}
for b in range(B):
    si = rng.integers(0, len(sp), len(sp)); t = cc(m_s[si].mean(0), S_s[si].mean(0))
    for k, (mb, Sb) in hw.items():
        bi = rng.integers(0, 20, 20); boot[k][b] = ex(mb[bi], Sb[bi], t) + pen(mb, Sb)
G = {"count": ["anatomy", "raw_s10", "raw_s20", "raw_s30"], "proximity": ["proximity_s0", "proximity_s10", "proximity_s20", "proximity_s30"], "length-corrected": ["binned_s0"], "homotopic": ["raw_homotopic_s0"], "random": ["random_1", "random_8"]}
mean = lambda g, src: np.mean([src[k] for k in G[g]], 0); rows = []
def cmp(name, a, b):
    d = a[1] - b[1]; lo, hi = np.percentile(d, [2.5, 97.5]); rows.append(dict(comparison=name, difference=a[0] - b[0], lo=lo, hi=hi, share_positive=float((d > 0).mean())))
P = lambda g: (mean(g, point), mean(g, boot))
cmp("PRIMARY mean count - mean proximity", P("count"), P("proximity"))
cmp("homotopic - best count", P("homotopic"), (max(point[k] for k in G["count"]), np.max([boot[k] for k in G["count"]], 0)))
cmp("homotopic - mean count", P("homotopic"), P("count"))
cmp("length-corrected - mean proximity", P("length-corrected"), P("proximity"))
cmp("mean proximity - mean random", P("proximity"), P("random"))
cmp("mean count - mean random", P("count"), P("random"))
t = pd.DataFrame(rows); t.to_csv(D / "endpoints.csv", index=False); pd.set_option("display.width", 200); print(t.round(4).to_string(index=False))
print({k: round(float(v), 4) for k, v in point.items()})
