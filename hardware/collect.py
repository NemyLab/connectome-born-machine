#!/usr/bin/env python3
"""Retrieve the jobs of a submission and store the measured bits per circuit.

    python hardware/collect.py --dir results/hardware/pilot_ibm_aachen_fractional

Writes raw/<circuit id>.npy ((shots, n) array of 0/1; column k = region k; 1 = active), calibration.npz
(readout error of every physical qubit: p01 = P(read 1 | prepared 0), p10 = P(read 0 | prepared 1)) and usage.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hw_common import bits_from_pub

p = argparse.ArgumentParser(); p.add_argument("--dir", type=Path, required=True); args = p.parse_args()
sub = json.load(open(args.dir / "submission.json"))
if sub["protocol"]["dry_run"]:
    raise SystemExit("This is a dry run; its results are already in raw/.")
from qiskit_ibm_runtime import QiskitRuntimeService
service = QiskitRuntimeService()
n_of = {c["id"]: c["n"] for c in sub["circuits"]}
parts, cal0, cal1, usage = {}, [], [], []
for rec in sub["jobs"]:
    job = service.job(rec["job_id"])
    status = str(job.status())
    if "DONE" not in status.upper():
        raise SystemExit(f"job {rec['job_id']} is {status}; try again later")
    res = job.result()
    try:
        usage.append(dict(job_id=rec["job_id"], usage=job.usage(), metrics=job.metrics()))
    except Exception as e:
        usage.append(dict(job_id=rec["job_id"], error=str(e)))
    for k, pub in enumerate(rec["pubs"]):
        if pub["id"] == "cal0":
            cal0.append(bits_from_pub(res[k], 10**6))
        elif pub["id"] == "cal1":
            cal1.append(bits_from_pub(res[k], 10**6))
        else:
            parts.setdefault(pub["id"], []).append(bits_from_pub(res[k], n_of[pub["id"]]))
raw = args.dir / "raw"; raw.mkdir(exist_ok=True)
for cid, chunks in parts.items():
    np.save(raw / f"{cid}.npy", np.concatenate(chunks))
c0, c1 = np.concatenate(cal0), np.concatenate(cal1)
np.savez(args.dir / "calibration.npz", p01=c0.mean(0), p10=1.0 - c1.mean(0))
json.dump(usage, open(args.dir / "usage.json", "w"), indent=1, default=str)
print(f"{len(parts)} circuits collected; median readout error p01 {np.median(c0.mean(0)):.4f}, p10 {np.median(1 - c1.mean(0)):.4f}")
