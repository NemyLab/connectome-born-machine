#!/usr/bin/env python3
"""Transpile a set of trained circuits for an IBM processor and submit them with SamplerV2.

    python hardware/submit.py --set pilot --backend ibm_aachen --mode fractional --shots 20000
    python hardware/submit.py --set pilot --dry-run            # no IBM account, no QPU time

Nothing is submitted unless --submit is given; without it the script stops after transpilation and prints
what it would send. --dry-run transpiles against a fake 156-qubit Heron and simulates without noise.

Modes
  fractional  Heron with fractional RZZ gates; dynamical decoupling; no Pauli twirling (IBM does not support
              gate twirling together with fractional gates).
  cz          standard CZ basis; dynamical decoupling; no twirling.
  cz_twirled  standard CZ basis; dynamical decoupling; Pauli twirling of the two-qubit gates.

Design
  * each circuit: best of --transpile-seeds transpilations (optimisation level 3) by estimated fidelity from
    the calibration data, or by two-qubit gate count when no errors are reported; circuits that use a
    two-qubit gate with reported error above --max-2q-error are rejected;
  * the shots of every circuit are split into --repeats equal parts and all parts are shuffled, so that
    slow drift of the processor affects the anatomical circuit and its controls alike;
  * two calibration circuits (all qubits prepared in 0, all in 1) in every job give the readout error of
    every physical qubit;
  * the classical bit k of every circuit is region k; the physical qubit behind it is stored.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition, RemoveIdentityEquivalent

from hw_common import ROOT, best_native_layout, bits_from_pub, error_summary, fixed_layouts, native_edges, estimated_fidelity, load_set, max_two_qubit_error, measured_physical_qubits, two_qubit_stats

p = argparse.ArgumentParser()
p.add_argument("--set", required=True)
p.add_argument("--backend", default="fake_fez")
p.add_argument("--mode", choices=["fractional", "cz", "cz_twirled"], default="fractional")
p.add_argument("--shots", type=int, default=100_000, help="per circuit, summed over repeats")
p.add_argument("--repeats", type=int, default=5)
p.add_argument("--transpile-seeds", type=int, default=10)
p.add_argument("--max-2q-error", type=float, default=0.03)
p.add_argument("--max-shots-per-job", type=int, default=1_000_000)
p.add_argument("--order-seed", type=int, default=2026)
p.add_argument("--dry-run", action="store_true")
p.add_argument("--dry-run-shots", type=int, default=4000)
p.add_argument("--submit", action="store_true")
p.add_argument("--force", action="store_true")
p.add_argument("--rep-delay", type=float, default=None, help="delay between shots in seconds (default: the processor's own)")
p.add_argument("--out", type=Path, default=None)
args = p.parse_args()

out = args.out or ROOT / "results/hardware" / f"{args.set}_{args.backend}_{args.mode}"
out.mkdir(parents=True, exist_ok=True)
sub_path = out / "submission.json"
if sub_path.exists() and not args.dry_run:
    raise SystemExit(f"{sub_path} exists. Refusing a possible duplicate submission; use another --out.")

backend_cz = None
if args.dry_run:
    bj = ROOT / "results/hardware" / f"backend_{args.backend}.json"
    if bj.exists():                                # dry run on the saved coupling map of the real processor (no noise data)
        from qiskit.providers.fake_provider import GenericBackendV2
        bd = json.load(open(bj))
        backend = GenericBackendV2(bd["num_qubits"], basis_gates=["cz", "rz", "sx", "x", "id"], coupling_map=[[a, b] for a, b, _ in bd["couplers"]], seed=1)
    else:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        backend = FakeFez()
    fractional = False
    if args.mode == "fractional":
        print("dry run: the fake backend has no fractional gates; transpiling to CZ instead (two-stage layout still exercised)")
        backend_cz = backend
else:
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    fractional = args.mode == "fractional"
    backend = service.backend(args.backend, use_fractional_gates=fractional)
    if not backend.status().operational:
        raise SystemExit(f"{args.backend} is not operational")
    if fractional:
        backend_cz = service.backend(args.backend, use_fractional_gates=False)
        print("reported errors, fractional target: rzz", error_summary(backend.target, "rzz"), "| cz", error_summary(backend.target, "cz"))

fold = None
if fractional:
    from qiskit_ibm_runtime.transpiler.passes import FoldRzzAngle
    fold = PassManager([FoldRzzAngle(), Optimize1qGatesDecomposition(target=backend.target), RemoveIdentityEquivalent(target=backend.target)])

def select_key(t, target):
    worst = max_two_qubit_error(t, target); k, d = two_qubit_stats(t); f = estimated_fidelity(t, target)
    return (worst > args.max_2q_error, -(f if f is not None else 0.0), k, d), worst, k, d, f


circuits = load_set(args.set)
native = native_edges(args.set)
fixed = fixed_layouts(args.set)
for cid, (bname, _) in fixed.items():
    if bname and not args.dry_run and bname != backend.name:
        raise SystemExit(f"{cid} was designed for the qubits of {bname}, not {backend.name}")
records, isa = [], {}
for cid, logical, n in circuits:
    # Fractional mode: IBM reports no usable errors for fractional gates, so the qubits are chosen with the
    # standard (CZ) calibration data first and the fractional circuit is then routed from that layout.
    layout = None
    if cid in fixed:
        layout = fixed[cid][1]                     # circuit designed for these physical qubits; no search, no routing
    elif cid in native:
        # the gate graph fits the lattice: search for the best physical qubits directly (no routing needed)
        layout = best_native_layout(n, native[cid], (backend_cz or backend).target, args.max_2q_error)
        if layout is None:
            print(f"  {cid}: no routing-free placement found; falling back to the transpiler")
    if layout is None and backend_cz is not None and cid not in fixed:
        cands = [generate_preset_pass_manager(optimization_level=3, backend=backend_cz, seed_transpiler=seed).run(logical) for seed in range(args.transpile_seeds)]
        t_cz = min(cands, key=lambda t: select_key(t, backend_cz.target)[0])
        layout = t_cz.layout.initial_index_layout(filter_ancillas=True)
    best = None
    for seed in range(4 * args.transpile_seeds):
        if seed >= args.transpile_seeds and best is not None and not best[2]["uses_coupler_above_limit"]:
            break                                  # extra seeds are tried only while every candidate uses a bad coupler
        t = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=seed, initial_layout=layout).run(logical)
        if fold is not None:
            t = fold.run(t)
            bad = [float(i.operation.params[0]) for i in t.data if i.operation.name == "rzz" and not (-1e-10 <= float(i.operation.params[0]) <= np.pi / 2 + 1e-10)]
            if bad:
                raise SystemExit(f"{cid}: RZZ angle outside [0, pi/2] after folding: {bad[:3]}")
        try:
            backend.check_faulty(t)
        except Exception as e:                                   # fake backends have no check_faulty
            if not args.dry_run:
                print(f"  {cid} seed {seed}: rejected ({e})"); continue
        # circuits that avoid every coupler above the error limit come first; then estimated fidelity, gate count, depth
        key, worst, k, d, f = select_key(t, backend.target)
        if best is None or key < best[0]:
            best = (key, t, dict(transpiler_seed=seed, two_qubit_gates=k, two_qubit_depth=d, estimated_fidelity=f, worst_two_qubit_error=worst,
                                 uses_coupler_above_limit=bool(worst > args.max_2q_error)))
    if best is None:
        raise SystemExit(f"{cid}: no transpilation passed the faulty-qubit check")
    if best[2]["estimated_fidelity"] is not None and best[2]["estimated_fidelity"] < 1e-3 and not args.dry_run and not args.force:
        raise SystemExit(f"{cid}: estimated fidelity {best[2]['estimated_fidelity']:.3g}. A qubit or gate in this circuit is reported as broken; "
                         "nothing was submitted. (--force overrides.)")
    if best[2]["uses_coupler_above_limit"]:
        print(f"  WARNING {cid}: every transpilation used a coupler with error above {args.max_2q_error}; kept the best one")
    isa[cid] = best[1]
    records.append(dict(id=cid, n=n, physical_qubits=measured_physical_qubits(best[1]), **best[2]))
    ops = best[1].count_ops()
    print(f"{cid:28s} 2q gates {best[2]['two_qubit_gates']:5d} (rzz {ops.get('rzz', 0)}, cz {ops.get('cz', 0)}) depth {best[2]['two_qubit_depth']:4d} "
          f"est. fidelity {best[2]['estimated_fidelity']:.3g} worst 2q error {best[2]['worst_two_qubit_error']:.3g}")

nq = backend.num_qubits
cal0 = QuantumCircuit(nq, nq); cal0.measure(range(nq), range(nq))
cal1 = QuantumCircuit(nq, nq); cal1.x(range(nq)); cal1.measure(range(nq), range(nq))
cal_pm = generate_preset_pass_manager(optimization_level=0, backend=backend, initial_layout=list(range(nq)))
cal = {"cal0": cal_pm.run(cal0), "cal1": cal_pm.run(cal1)}

shots_per_pub = args.shots // args.repeats
rng = np.random.default_rng(args.order_seed)
order = [(cid, r) for cid, _, _ in circuits for r in range(args.repeats)]
rng.shuffle(order)
per_job = max(1, args.max_shots_per_job // shots_per_pub)
jobs = [order[i:i + per_job] for i in range(0, len(order), per_job)]
cal_shots = shots_per_pub        # the service requires the same number of shots for every circuit in a job
total = len(order) * shots_per_pub + 2 * cal_shots * len(jobs)
print(f"\n{len(circuits)} circuits x {args.repeats} repeats x {shots_per_pub} shots, {len(jobs)} job(s), "
      f"{total:,} shots in total including calibration; backend {backend.name}; mode {args.mode}")

protocol = dict(set=args.set, backend=backend.name, mode=args.mode, fractional_gates=fractional, shots_per_circuit=shots_per_pub * args.repeats,
                repeats=args.repeats, shots_per_pub=shots_per_pub, calibration_shots=cal_shots, dynamical_decoupling="XY4",
                gate_twirling=args.mode == "cz_twirled", measurement_twirling=False, rep_delay=args.rep_delay, order_seed=args.order_seed, dry_run=args.dry_run,
                created_utc=datetime.now(timezone.utc).isoformat())
try:
    import qiskit, qiskit_ibm_runtime
    protocol["versions"] = dict(qiskit=qiskit.__version__, qiskit_ibm_runtime=qiskit_ibm_runtime.__version__)
except Exception:
    pass

if args.dry_run:
    from qiskit_aer import AerSimulator
    sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=64)
    raw = out / "raw"; raw.mkdir(exist_ok=True)
    for cid, _, n in circuits:
        res = sim.run(isa[cid], shots=args.dry_run_shots, seed_simulator=1).result()
        class _R:                                                # same access pattern as a SamplerV2 result
            def __init__(self, counts): self.data = type("D", (), {"meas": type("B", (), {"get_counts": lambda s, c=counts: c})()})()
        np.save(raw / f"{cid}.npy", bits_from_pub(_R(res.get_counts()), n))
    q = nq
    np.savez(out / "calibration.npz", p01=np.zeros(q), p10=np.zeros(q))
    json.dump(dict(protocol=protocol, circuits=records, jobs=[]), open(sub_path, "w"), indent=1)
    print(f"dry run written to {out}")
elif not args.submit:
    print("\nNot submitted (add --submit to send the jobs).")
else:
    from qiskit_ibm_runtime import Batch, SamplerV2 as Sampler
    job_records = []
    with Batch(backend=backend) as batch:
        sampler = Sampler(mode=batch)
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
        sampler.options.twirling.enable_gates = args.mode == "cz_twirled"
        sampler.options.twirling.enable_measure = False
        if args.rep_delay is not None:
            sampler.options.execution.rep_delay = args.rep_delay
        sampler.options.environment.job_tags = ["CONNECTOME_BORN_MACHINE", args.set, args.mode]
        for chunk in jobs:
            pubs = [(isa[cid],) for cid, _ in chunk] + [(cal["cal0"],), (cal["cal1"],)]
            job = sampler.run(pubs, shots=shots_per_pub)
            job_records.append(dict(job_id=job.job_id(), pubs=[dict(id=cid, repeat=r) for cid, r in chunk] + [dict(id="cal0"), dict(id="cal1")]))
            print("submitted", job.job_id(), len(pubs), "PUBs")
    json.dump(dict(protocol=protocol, circuits=records, jobs=job_records), open(sub_path, "w"), indent=1)
    print(f"submission record: {sub_path}\nCollect with: python hardware/collect.py --dir {out}")
