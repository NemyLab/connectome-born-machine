#!/usr/bin/env python3
"""Save the coupling map and the current calibration data of a processor (no QPU time is used).

    python dump_backend.py --backend ibm_aachen
"""
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
from qiskit_ibm_runtime import QiskitRuntimeService

p = argparse.ArgumentParser(); p.add_argument("--backend", required=True); a = p.parse_args()
b = QiskitRuntimeService().backend(a.backend); t = b.target
def err(nm, q):
    try:
        e = t[nm][q].error; return None if e is None else float(e)
    except Exception:
        return None
two = [nm for nm in ("cz", "ecr", "cx") if nm in t.operation_names][0]
out = dict(backend=b.name, num_qubits=t.num_qubits, two_qubit_gate=two, saved_utc=datetime.now(timezone.utc).isoformat(),
           operations=sorted(t.operation_names), couplers=[[int(q[0]), int(q[1]), err(two, q)] for q in t[two].keys()],
           readout_error=[err("measure", (q,)) for q in range(t.num_qubits)],
           sx_error=[err("sx", (q,)) for q in range(t.num_qubits)],
           default_rep_delay=getattr(b, "default_rep_delay", None), rep_delay_range=list(getattr(b, "rep_delay_range", None) or []))
print("default repetition delay (s):", out["default_rep_delay"], "| allowed range:", out["rep_delay_range"])
f = Path(__file__).resolve().parents[1] / "results/hardware" / f"backend_{b.name}.json"; f.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(f, "w")); print("written", f)
