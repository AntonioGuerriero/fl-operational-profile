#!/usr/bin/env python3
"""
Runs phases 1-4 for ONE (dataset, seed). Each phase runs from the seed folder (everything is relative to the
current folder, as in the original scripts) with RUN_SEED set.

  1  federated training     flwr run .                      -> saved_model/round1..5/weight_*.npy, fed_eval_metrics.csv
  2  pool and test set      export_test_operational.py      -> test_set.csv, operational_set.csv, per_class_accuracy.csv, sanity_check.json
  3  operational samples    evaluate_after_training_csv.py  -> operational_samples/<profile>/op_sample_set_0..29.csv, results.csv, seed_info_*.json
  4  strategy evaluation    operational_samples/profiles_evaluation.py (cwd = operational_samples)
                                                            -> results_<profile>_sample_size_50.csv, seed_info_profiles_evaluation.json

Phase 1 (hours) is optional: by default phases 2-4 run from the round-5 weights, which must already be there.

Idempotence: for each phase the script says what it does (the status words it prints are Italian).
  - all expected outputs present   -> skipped (SALTATA), listing what is there
  - none present                   -> run (ESEGUITA)
  - some but not all (interrupted) -> stops and says which are missing; --force redoes the phase
  --force redoes the requested phases even if their outputs exist (it overwrites them).

Prerequisite: the seed folder, with its links, created by make_seed_dirs.py, and the dataset's base files.
Usage:
  python3 run_pipeline.py DATASET SEED [--root ROOT] [--phases 2 3 4] [--force] [--compare REFERENCE_ROOT]
  DATASET: CIFAR10 FMNIST Covertype FinancialSentiment Sentiment140
--compare: at the end, compares the outputs of phases 2-4 byte for byte with those of a reference tree.
The interpreter is the one that runs this script (sys.executable): launch it from the environment you installed.
"""
import argparse
import filecmp
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_seed_dirs import SEED_DIRS                      # base del dataset e cartelle dei seed (dichiarazione autorevole)

PROFILES = {
    "CIFAR10": ["uniform", "random", "unbalanced_0to4", "unbalanced_5to9"],
    "FMNIST": ["uniform", "random", "unbalanced_0to4", "unbalanced_5to9"],
    "Covertype": ["uniform", "random", "unbalanced_0to3", "unbalanced_3to6"],
    "FinancialSentiment": ["uniform", "random", "unbalanced_0to1", "unbalanced_1to2"],
    "Sentiment140": ["uniform", "random", "unbalanced_0", "unbalanced_1"],
}
N_SETS = 30


def seed_dir(ds, seed):
    base, seeds, *_ = SEED_DIRS[ds]
    rel = f"rerun_multiseed/seed_{seed}"
    if rel not in seeds:                                   # seed 42 di Covertype/Financial/Sentiment sta in rerun_v2
        rel = "rerun_v2" if (seed == 42 and "rerun_v2" in seeds) else None
    if rel is None:
        raise SystemExit(f"{ds}: nessuna cartella dichiarata per il seed {seed}")
    return base, rel


def outputs(ds, phase):
    """Elenco dei file attesi (relativi alla cartella del seed) come output di una fase."""
    pr = PROFILES[ds]
    if phase == 1:
        return [f"saved_model/round{r}/weight_0.npy" for r in range(1, 6)] + ["fed_eval_metrics.csv"]
    if phase == 2:
        return ["test_set.csv", "operational_set.csv", "per_class_accuracy.csv"]
    if phase == 3:
        return (["operational_samples/seed_info_evaluate_after_training_csv.json"]
                + [f"operational_samples/{p}/results.csv" for p in pr]
                + [f"operational_samples/{p}/op_sample_set_{i}.csv" for p in pr for i in range(N_SETS)])
    if phase == 4:
        return ["operational_samples/seed_info_profiles_evaluation.json"] + \
               [f"operational_samples/results_{p}_sample_size_50.csv" for p in pr]
    raise ValueError(phase)


PREREQ = {2: ["saved_model/round5"], 3: ["operational_set.csv"], 4: ["test_set.csv", "operational_samples/uniform/op_sample_set_0.csv"]}
NAMES = {1: "training federato", 2: "export di pool e test set", 3: "campioni operazionali", 4: "valutazione delle strategie"}


def run_cmd(cmd, cwd, env, tag):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=env)
    return r.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(SEED_DIRS))
    ap.add_argument("seed", type=int)
    ap.add_argument("--root", default=str(HERE.parent))
    ap.add_argument("--phases", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--run-config", default=None,
                    help="phase 1 only: replaces the flwr run configuration (e.g. \"num-server-rounds=1 local-epochs=1\"); "
                         "it tests the wiring, and the resulting run does NOT produce the final weights")
    a = ap.parse_args()

    base, rel = seed_dir(a.dataset, a.seed)
    exp = Path(a.root) / "experiments"
    sdir = exp / base / rel
    basedir = exp / base
    tag = f"[{a.dataset} seed={a.seed}]"
    if not sdir.is_dir():
        sys.exit(f"{tag} manca {sdir}: eseguire prima make_seed_dirs.py")
    env = dict(os.environ, RUN_SEED=str(a.seed), PYTHONHASHSEED="42")
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")    # flwr/flower-simulation dell'ambiente
    env.pop("FLOP_ROOT", None)
    if "NLTK_DATA" not in env and (Path(a.root) / "nltk_data").is_dir():      # stopword inglesi di Financial Sentiment
        env["NLTK_DATA"] = str(Path(a.root) / "nltk_data")
    py = sys.executable
    scripts = {2: [py, str(basedir / "export_test_operational.py")],
               3: [py, str(basedir / "evaluate_after_training_csv.py")],
               4: [py, str(basedir / "operational_samples" / "profiles_evaluation.py")]}
    cwds = {1: sdir, 2: sdir, 3: sdir, 4: sdir / "operational_samples"}
    print(f"{tag} cartella: {sdir}\n{tag} interprete: {py}", flush=True)
    summary = []
    for ph in sorted(a.phases):
        if ph not in (1, 2, 3, 4):
            sys.exit(f"fase sconosciuta: {ph}")
        exp_out = outputs(a.dataset, ph)
        if ph == 1 and a.run_config:                       # corsa ridotta di prova: solo round 1 e il CSV
            exp_out = ["saved_model/round1/weight_0.npy", "fed_eval_metrics.csv"]
        present = [o for o in exp_out if (sdir / o).exists()]
        missing = [o for o in exp_out if not (sdir / o).exists()]
        label = f"fase {ph} ({NAMES[ph]})"
        if ph == 1:
            present = [o for o in present]          # il training scrive anche round1-4: basta round5 + il CSV
        if present and not missing and not a.force:
            print(f"{tag} {label}: SALTATA, tutti i {len(present)} output attesi sono gia' presenti "
                  f"(es. {present[0]}); --force per rifarla", flush=True)
            summary.append((ph, "SALTATA", 0.0))
            continue
        if present and missing and not a.force:
            sys.exit(f"{tag} {label}: output PARZIALI ({len(present)} presenti, {len(missing)} mancanti, es. {missing[0]}): "
                     f"esecuzione interrotta? Non proseguo; usare --force per rifarla da capo.")
        pre_all = PREREQ.get(ph, []) if ph != 4 else ["test_set.csv"] + outputs(a.dataset, 3)       # la fase 4 usa TUTTI gli output della 3
        pre_missing = [pre for pre in pre_all if not (sdir / pre).exists()]
        if pre_missing:
            sys.exit(f"{tag} {label}: mancano {len(pre_missing)} prerequisiti (output della fase precedente o pesi del round 5), "
                     f"es. {pre_missing[0]}")
        if present and a.force:
            print(f"{tag} {label}: --force, sovrascrivo {len(present)} output esistenti", flush=True)
        if ph == 4:
            (sdir / "operational_samples").mkdir(exist_ok=True)
        cmd = [os.path.join(os.path.dirname(py), "flwr"), "run", "."] if ph == 1 else scripts[ph]
        if ph == 1 and a.run_config:
            cmd += ["--run-config", a.run_config]
            print(f"{tag} {label}: ATTENZIONE configurazione ridotta ({a.run_config}): prova del cablaggio, non il training vero", flush=True)
        print(f"{tag} {label}: ESEGUO  {' '.join(cmd[-2:] if ph != 1 else cmd)}", flush=True)
        rc, dt = run_cmd(cmd, cwds[ph], env, tag)
        if rc != 0:
            sys.exit(f"{tag} {label}: FALLITA (codice {rc}) dopo {dt:.0f} s")
        missing = [o for o in exp_out if not (sdir / o).exists()]
        if missing:
            sys.exit(f"{tag} {label}: finita ma mancano {len(missing)} output attesi (es. {missing[0]})")
        print(f"{tag} {label}: ESEGUITA in {dt:.0f} s", flush=True)
        summary.append((ph, "ESEGUITA", dt))
    print(f"\n{tag} riepilogo: " + "; ".join(f"fase {p} {s}" + (f" {d:.0f} s" if s == "ESEGUITA" else "") for p, s, d in summary), flush=True)

    if a.compare:
        ref = Path(a.compare) / "experiments" / base / rel
        print(f"\n{tag} confronto degli output (fasi 2-4) con {ref}", flush=True)
        tot = same = 0
        diffs, no_ref = [], []
        for ph in (2, 3, 4):
            for o in outputs(a.dataset, ph) + (["sanity_check.json"] if ph == 2 else []):
                p_new, p_ref = sdir / o, ref / o
                if not p_new.exists():
                    continue
                if not p_ref.exists():
                    no_ref.append(o)
                    continue
                tot += 1
                if filecmp.cmp(p_new, p_ref, shallow=False):
                    same += 1
                else:
                    diffs.append(o)
        print(f"{tag} file confrontati {tot}: identici byte per byte {same}, diversi {len(diffs)}, senza riferimento committato {len(no_ref)}", flush=True)
        for o in no_ref:
            print(f"{tag}   (nessun riferimento committato per {o})")
        for o in diffs[:8]:
            print(f"{tag}   DIVERSO: {o}")
        sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
