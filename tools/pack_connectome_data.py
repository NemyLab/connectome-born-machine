#!/usr/bin/env python3
"""Pack the EBRAINS Schaefer-100 BOLD signals and connectomes into one small file.

Usage (on the Mac, in the folder that holds the two unzipped dataset folders):

    python3 pack_connectome_data.py /path/to/connectome_machine

Expects inside that folder:
    100-Schaefer17Networks_BOLD/<subject>/rfMRI_REST{1,2}_{LR,RL}_BOLD.tsv
    100-Schaefer17Networks_Connectomes/<subject>/*.csv

Writes connectome_pack.npz (a few tens of MB) next to the script. Needs only numpy.
Nothing is modified in the input folders.
"""
import sys
from pathlib import Path

import numpy as np

RUNS = ["REST1_LR", "REST1_RL", "REST2_LR", "REST2_RL"]
N_FLOAT_SUBJECTS = 10       # subjects whose full (float16) time series are kept for checks


def load_table(path):
    for delim in ("\t", ",", None):
        try:
            a = np.loadtxt(path, delimiter=delim)
            if a.ndim == 2 and min(a.shape) > 1:
                return a
        except Exception:
            continue
    # fall back: skip a header row / index column
    a = np.genfromtxt(path, delimiter="\t" if path.suffix == ".tsv" else ",", skip_header=1)
    if np.isnan(a[:, 0]).all():
        a = a[:, 1:]
    return a


def main(root):
    root = Path(root)
    bold_dir = next(p for p in root.iterdir() if p.is_dir() and "BOLD" in p.name)
    conn_dir = next(p for p in root.iterdir() if p.is_dir() and "Connectome" in p.name)
    subjects = sorted(p.name for p in bold_dir.iterdir() if p.is_dir())
    print(f"{len(subjects)} subjects in {bold_dir.name}")

    bits, lengths, fc, means, stds, floats, kept, notes = [], [], [], [], [], [], [], []
    conn = {}
    for k, sub in enumerate(subjects):
        runs_ok, z_runs = True, []
        for run in RUNS:
            f = bold_dir / sub / f"rfMRI_{run}_BOLD.tsv"
            if not f.exists():
                runs_ok = False
                notes.append(f"{sub}: missing {f.name}")
                break
            x = load_table(f)
            if x.shape[0] < x.shape[1]:      # make it time x regions
                x = x.T
            if k == 0:
                print(f"  {f.name}: {x.shape[0]} time points x {x.shape[1]} regions")
            if not np.isfinite(x).all() or (x.std(0) == 0).any():
                runs_ok = False
                notes.append(f"{sub}: non-finite or constant signal in {f.name}")
                break
            means.append(x.mean(0)); stds.append(x.std(0))
            z_runs.append((x - x.mean(0)) / x.std(0))
        if not runs_ok:
            continue
        kept.append(sub)
        z = np.concatenate(z_runs)                       # z-scored per run, then concatenated
        lengths.append([len(r) for r in z_runs])
        bits.append(np.packbits(z > 0, axis=None))       # 1 = above the run mean
        fc.append(np.corrcoef(z.T).astype(np.float16))
        if len(floats) < N_FLOAT_SUBJECTS:
            floats.append(z.astype(np.float16))
        cdir = conn_dir / sub
        if cdir.exists():
            for f in sorted(cdir.glob("*.csv")) + sorted(cdir.glob("*.tsv")):
                if "FC" in f.name:                       # functional matrices are recomputed above
                    continue
                conn.setdefault(f.stem, {})[sub] = load_table(f).astype(np.float32)
        else:
            notes.append(f"{sub}: no connectome folder")
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(subjects)}")

    n_regions = fc[0].shape[0]
    out = dict(subjects=np.array(kept), runs=np.array(RUNS), run_lengths=np.array(lengths),
               n_regions=n_regions, bold_bits=np.stack(bits), fc=np.stack(fc),
               region_mean=np.array(means, dtype=np.float32), region_std=np.array(stds, dtype=np.float32),
               bold_float16=np.stack(floats), float_subjects=np.array(kept[:len(floats)]),
               notes=np.array(notes))
    for name, d in conn.items():
        have = [s for s in kept if s in d]
        out[f"conn_{name}"] = np.stack([d[s] for s in have])
        out[f"conn_{name}_subjects"] = np.array(have)
        print(f"  connectome file '{name}': {len(have)} subjects, shape {d[have[0]].shape}")
    target = Path(__file__).resolve().parent / "connectome_pack.npz"
    np.savez_compressed(target, **out)
    print(f"kept {len(kept)} subjects, {len(notes)} notes")
    for n in notes[:20]:
        print("  note:", n)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
