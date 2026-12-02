"""Build hardware/manifest.json and hardware/predictions/*.npz (classical predictions and held-out targets)."""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r4_common import *

man = {"sets": {}}; PRED = ROOT / "hardware/predictions"; PRED.mkdir(parents=True, exist_ok=True)
def add(set_name, cid, path, te):
    a = np.load(path); n = len(a["theta"])
    man["sets"].setdefault(set_name, []).append(dict(id=cid, angles=str(path.relative_to(ROOT)), n=n, pair_gates=int(np.count_nonzero(np.triu(a["Theta"], 1)))))
    f = PRED / f"{cid}.npz"
    if not f.exists():
        m, M = fast.moments((a["theta"], a["Theta"], np.zeros((n, 0))), n_x=400000, seed=5)
        np.savez(f, mean=m, conn=M - np.outer(m, m))
te34 = Target(spins("reduced", 1.5), data.TEST, 34)
np.savez(PRED / "target_34.npz", mean=te34.mean, conn=te34.conn)
R4 = ROOT / "results/round4"
for cap in (3, 4, 6):
    for g in ["anatomy"] + [f"rewired_{s}" for s in range(1, 11)]:
        add("main34", f"n34_cap{cap}_{g}", R4 / f"angles_reduced_events_direct_cap{cap}_{g}.npz", te34)
man["sets"]["pilot"] = [x for x in man["sets"]["main34"] if x["id"] in ("n34_cap6_anatomy", "n34_cap6_rewired_1")]
full = sorted((R4 / "full3pc").glob("*.npz")) if (R4 / "full3pc").exists() else []
if len(full) == 21:
    te100 = Target(spins("full", 1.5), data.TEST, 100); np.savez(PRED / "target_100.npz", mean=te100.mean, conn=te100.conn)
    for f in full:
        add("main100", f"n100_3pc_{f.stem}", f, te100)
    man["sets"]["pilot100"] = [x for x in man["sets"]["main100"] if x["id"] in ("n100_3pc_anatomy", "n100_3pc_rewired_1")]
json.dump(man, open(ROOT / "hardware/manifest.json", "w"), indent=1)
print({k: len(v) for k, v in man["sets"].items()})
