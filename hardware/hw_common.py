"""Shared pieces of the hardware scripts. Needs only numpy, qiskit and (for real runs) qiskit-ibm-runtime."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbm.circuits import iqp_circuit  # noqa: E402

MANIFEST = ROOT / "hardware/manifest.json"


def load_set(name: str):
    """List of (circuit id, logical circuit with measurements, number of qubits) for a circuit set."""
    man = json.load(open(MANIFEST))
    out = []
    for item in man["sets"][name]:
        a = np.load(ROOT / item["angles"])
        out.append((item["id"], iqp_circuit(a["theta"], a["Theta"]), int(len(a["theta"]))))
    return out


def fixed_layouts(name: str):
    """Circuit id -> physical qubit of every region, for circuits designed for specific qubits of a processor."""
    man = json.load(open(MANIFEST)); out = {}
    for item in man["sets"][name]:
        a = np.load(ROOT / item["angles"])
        if "layout" in a.files:
            out[item["id"]] = (item.get("backend"), [int(q) for q in a["layout"]])
    return out


def native_edges(name: str):
    """For sets whose circuits fit the processor lattice without routing: circuit id -> list of gate pairs."""
    man = json.load(open(MANIFEST)); out = {}
    for item in man["sets"][name]:
        if item.get("native"):
            T = np.load(ROOT / item["angles"])["Theta"]
            out[item["id"]] = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(T, 1)))]
    return out


def best_native_layout(n, edges, target, max_2q_error=0.03, restarts=20, per_restart=300, seed=0):
    """Place a circuit whose gate graph is a subgraph of the device lattice on the best physical qubits.
    Enumerates embeddings (VF2) into the device graph without couplers above the error limit and scores each
    by the product of (1 - error) over its couplers (two CZ per gate) and its readouts.
    Returns the list physical_qubit[logical_qubit] or None if no embedding exists."""
    import rustworkx as rx
    nq = target.num_qubits
    def err(nm, q):
        try:
            e = target[nm][q].error
            return None if e is None else float(e)
        except Exception:
            return None
    two = "cz" if "cz" in target.operation_names else "ecr"
    cost = {}
    for q in target[two].keys():
        e = err(two, q)
        if e is not None and e <= max_2q_error:
            cost[tuple(sorted(q))] = min(cost.get(tuple(sorted(q)), 1.0), e)
    ro = np.array([err("measure", (q,)) if err("measure", (q,)) is not None else 0.0 for q in range(nq)])
    rng = np.random.default_rng(seed); best = None
    log = rx.PyGraph(); log.add_nodes_from(range(n)); log.add_edges_from_no_data([tuple(e) for e in edges])
    for _ in range(restarts):
        perm = rng.permutation(nq); inv = np.argsort(perm)                 # relabel the device so that the search starts elsewhere
        dev = rx.PyGraph(); dev.add_nodes_from(range(nq)); dev.add_edges_from_no_data([(int(inv[a]), int(inv[b])) for a, b in cost])
        for k, mp in enumerate(rx.vf2_mapping(dev, log, subgraph=True, induced=False, id_order=False)):
            phys = np.empty(n, int)
            for d, l in mp.items():
                phys[l] = perm[d]
            score = sum(2 * np.log(1 - cost[tuple(sorted((int(phys[i]), int(phys[j]))))]) for i, j in edges) + np.log(1 - ro[phys]).sum()
            if best is None or score > best[0]:
                best = (score, phys.tolist())
            if k + 1 >= per_restart:
                break
    return None if best is None else best[1]


def two_qubit_stats(circ):
    names = {"cz", "rzz", "ecr", "cx"}
    k = sum(1 for inst in circ.data if inst.operation.name in names)
    d = circ.depth(lambda inst: inst.operation.name in names)
    return k, d


def gate_error(target, name, q):
    """Reported error of a gate. IBM does not report meaningful errors for fractional RZZ gates, so for
    rzz the error of the CZ gate on the same pair of qubits is used as a stand-in."""
    def get(nm, qq):
        try:
            return target[nm][qq].error
        except Exception:
            return None
    if name == "rzz":
        for qq in (q, q[::-1]):
            e = get("cz", qq)
            if e is not None:
                return e
        return None
    return get(name, q)


def estimated_fidelity(circ, target):
    """Product of (1 - reported error) over gates and measurements; None if the target reports no errors."""
    logf = 0.0; seen = False
    for inst in circ.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        q = tuple(circ.find_bit(b).index for b in inst.qubits)
        err = gate_error(target, name, q)
        if err is not None:
            logf += np.log(max(1e-12, 1.0 - float(err))); seen = True
    return float(np.exp(logf)) if seen else None


def max_two_qubit_error(circ, target):
    worst = 0.0
    for inst in circ.data:
        if len(inst.qubits) == 2:
            q = tuple(circ.find_bit(b).index for b in inst.qubits)
            e = gate_error(target, inst.operation.name, q)
            if e is not None:
                worst = max(worst, float(e))
    return worst


def measured_physical_qubits(circ) -> list[int]:
    """Physical qubit read into classical bit k, for k = 0..n-1 (classical bit k = logical qubit k = region k)."""
    out = {}
    for inst in circ.data:
        if inst.operation.name == "measure":
            out[circ.find_bit(inst.clbits[0]).index] = circ.find_bit(inst.qubits[0]).index
    return [out[k] for k in range(len(out))]


def bits_from_pub(pub_result, n_bits: int) -> np.ndarray:
    """(shots, n_bits) array of 0/1, column k = classical bit k."""
    data = pub_result.data
    reg = getattr(data, "meas", None) or getattr(data, "c", None) or next(iter(data.values()))
    counts = reg.get_counts()
    rows = []
    for b, c in counts.items():
        bits = np.array([int(ch) for ch in b.replace(" ", "")[::-1][:n_bits]], dtype=np.uint8)
        rows.append(np.repeat(bits[None, :], c, axis=0))
    return np.concatenate(rows)


def error_summary(target, name):
    """Median, maximum and number of missing values of the reported error of a gate, for a quick look."""
    try:
        vals = [p.error if p is not None else None for p in target[name].values()]
    except Exception:
        return None
    have = [float(v) for v in vals if v is not None]
    return dict(n=len(vals), missing=len(vals) - len(have), median=float(np.median(have)) if have else None, max=float(np.max(have)) if have else None)
