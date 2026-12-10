#!/usr/bin/env python3
"""
Prepares a WORK folder for recomputing one (dataset, seed) from the model weights, starting from the package (which
is read-only): copies the package, makes the copy writable and removes from it the phase 2-4 outputs of that seed, so
that the phases really run (run_pipeline.py skips phases whose outputs exist). The package stays the reference of
the comparison.

  python3 prepare_recompute.py DATASET SEED --pkg PACKAGE --work WORK
  python3 WORK/experiments/run_pipeline.py DATASET SEED --root WORK --compare PACKAGE
  python3 WORK/experiments/run_rq4_seed.py DATASET SEED --root WORK \\
          --compare-csv PACKAGE/finetune_operational/results/finetune_results_N3_v3.csv

The package does not contain covertype.csv (188 MB). For Covertype, first run, in WORK/experiments/tabular_covertype,
  python3 make_covertype_csv.py     (downloads mstz/covertype; the file must have md5 ce30a27b651fb4127a986ef8619445e6)
The links in the seed folders already point to that file.
"""
import argparse
import os
import shutil
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_pipeline import outputs, seed_dir                  # noqa: E402  (elenco autorevole degli output attesi per fase)


def writable(root):
    for dp, dn, fn in os.walk(root):
        for n in dn + fn:
            p = Path(dp) / n
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | stat.S_IWUSR)
    Path(root).chmod(Path(root).stat().st_mode | stat.S_IWUSR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("seed", type=int)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    if work.exists():
        sys.exit(f"{work} esiste gia': usare una cartella nuova")
    shutil.copytree(a.pkg, work, symlinks=True)
    writable(work)
    base, rel = seed_dir(a.dataset, a.seed)
    sdir = work / "experiments" / base / rel
    removed = 0
    for ph in (2, 3, 4):
        for o in outputs(a.dataset, ph) + (["sanity_check.json"] if ph == 2 else []):
            if (sdir / o).exists():
                (sdir / o).unlink()
                removed += 1
    print(f"copiato {a.pkg} in {work}; tolti {removed} output delle fasi 2-4 di {a.dataset} seed {a.seed} ({base}/{rel})")


if __name__ == "__main__":
    main()
