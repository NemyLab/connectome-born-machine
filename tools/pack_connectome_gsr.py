#!/usr/bin/env python3
"""Pack the Schaefer-100 BOLD signals after linear detrending and global signal regression.

Usage (same folder and virtual environment as before):

    python pack_connectome_gsr.py /path/to/connectome_machine

For each run and region: remove a linear trend, regress out the global signal
(the mean over the 100 regions of the detrended run), z-score, and binarise at
zero. Writes connectome_pack_gsr.npz next to this script. Needs only numpy.
Nothing is modified in the input folders.

Note: white-matter and CSF signals are not part of this parcellated dataset, so
they cannot be regressed here; the source data are already ICA-FIX denoised.
"""
import sys
from pathlib import Path

import numpy as np

RUNS = ["REST1_LR", "REST1_RL", "REST2_LR", "REST2_RL"]
N_FLOAT_SUBJECTS = 10


def load_table(path):
    for delim in ("\t", ",", None):
        try:
            a = np.loadtxt(path, delimiter=delim)
            if a.ndim == 2 and min(a.shape) > 1:
                return a
        except Exception:
            continue
    raise ValueError(f"could not read {path}")


def clean(x):
    """x: time x regions. Returns the cleaned, z-scored run and the share of variance removed with the global signal."""
    t = np.arange(len(x), dtype=float)
    design = np.column_stack([np.ones_like(t), t - t.mean()])
    x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]        # linear detrend
    g = x.mean(1, keepdims=True)                                       # global signal
    beta = (g.T @ x) / (g.T @ g).item()
    r = x - g @ beta
    removed = 1.0 - r.var(0) / x.var(0)
    return (r - r.mean(0)) / r.std(0), removed


def main(root):
    root = Path(root)
    bold_dir = next(p for p in root.iterdir() if p.is_dir() and "BOLD" in p.name)
    subjects = sorted(p.name for p in bold_dir.iterdir() if p.is_dir())
    print(f"{len(subjects)} subjects in {bold_dir.name}")
    bits, fc, removed, floats, kept, notes = [], [], [], [], [], []
    for k, sub in enumerate(subjects):
        z_runs, ok = [], True
        for run in RUNS:
            f = bold_dir / sub / f"rfMRI_{run}_BOLD.tsv"
            if not f.exists():
                notes.append(f"{sub}: missing {f.name}"); ok = False; break
            x = load_table(f)
            if x.shape[0] < x.shape[1]:
                x = x.T
            if not np.isfinite(x).all() or (x.std(0) == 0).any():
                notes.append(f"{sub}: bad signal in {f.name}"); ok = False; break
            z, rem = clean(x)
            z_runs.append(z); removed.append(rem)
        if not ok:
            continue
        kept.append(sub)
        z = np.concatenate(z_runs)
        bits.append(np.packbits(z > 0, axis=None))
        fc.append(np.corrcoef(z.T).astype(np.float16))
        if len(floats) < N_FLOAT_SUBJECTS:
            floats.append(z.astype(np.float16))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(subjects)}")
    removed = np.array(removed, dtype=np.float32)
    target = Path(__file__).resolve().parent / "connectome_pack_gsr.npz"
    np.savez_compressed(target, subjects=np.array(kept), runs=np.array(RUNS), n_regions=z.shape[1],
                        bold_bits=np.stack(bits), fc=np.stack(fc), gs_variance_removed=removed,
                        bold_float16=np.stack(floats), float_subjects=np.array(kept[:len(floats)]),
                        notes=np.array(notes))
    print(f"kept {len(kept)} subjects, {len(notes)} notes")
    print(f"share of variance removed with the global signal: mean {removed.mean():.2f}")
    for n in notes[:20]:
        print("  note:", n)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
