#!/usr/bin/env python3
"""Pack the structural connectomes (Counts.csv, Lengths.csv) into one small file.

Usage:
    python pack_structural.py /path/to/connectome_machine

Looks for <subject>/Counts.csv and <subject>/Lengths.csv anywhere under the
folder whose name contains "Connectome" (in the EBRAINS layout they sit in
1StructuralConnectivity/<subject>/). Writes structural_pack.npz next to this
script. Needs only numpy. Nothing is modified in the input folders.
"""
import sys
from pathlib import Path

import numpy as np


def load_table(path):
    for delim in (",", "\t", None, ";"):
        try:
            a = np.loadtxt(path, delimiter=delim)
            if a.ndim == 2 and a.shape[0] == a.shape[1] and a.shape[0] > 1:
                return a
        except Exception:
            continue
    raise ValueError(f"could not read a square matrix from {path}")


def main(root):
    root = Path(root)
    conn_dir = next(p for p in root.iterdir() if p.is_dir() and "Connectome" in p.name)
    out, notes = {}, []
    for name in ("Counts", "Lengths"):
        files = sorted(conn_dir.rglob(f"{name}.csv"), key=lambda p: p.parent.name)
        mats, subs = [], []
        for f in files:
            try:
                mats.append(load_table(f).astype(np.float32))
                subs.append(f.parent.name)
            except Exception as e:
                notes.append(f"{f.parent.name}/{f.name}: {e}")
        if mats:
            out[name.lower()] = np.stack(mats)
            out[f"{name.lower()}_subjects"] = np.array(subs)
            print(f"{name}: {len(mats)} subjects, shape {mats[0].shape}, folder {files[0].parent.parent.name}")
        else:
            print(f"{name}: no files found")
    out["notes"] = np.array(notes)
    for n in notes[:20]:
        print("note:", n)
    target = Path(__file__).resolve().parent / "structural_pack.npz"
    np.savez_compressed(target, **out)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
