#!/usr/bin/env python3
"""
Dati per-seed dietro tab:delta (RQ1) e tab:mse (RQ3).

Per ogni (dataset, profilo, seed) legge results_<profilo>_sample_size_50.csv
(30 ripetizioni, scritto da operational_samples/profiles_evaluation.py) e scrive:

  rq1_acc_seed.csv   true_acc: accuratezza operazionale vera, media sulle 30
                     ripetizioni del seed (96 righe: 4 profili x 24 coppie
                     dataset-seed).
  rq3_mse_seed.csv   mse = mean((acc_k - true_acc)^2) sulle 30 ripetizioni del
                     seed, per ciascuna delle tre strategie k (288 righe).

Il seed e' l'unita' di replicazione: le 30 ripetizioni dentro un seed misurano
lo stesso modello. tab:mse riporta la media sui seed del migliore fra i tre MSE;
qui c'e' il dato sottostante, tutte le strategie, un seed per riga.

Seed e cartelle da rq2_multiseed_stats/config.py (Covertype senza il seed 3,
degenere). Colonna `profile`: nome del paper (uniform, random, unbalanced_v1,
unbalanced_v2); `profile_dir`: nome del file sorgente. v1/v2 sono i due
unbalanced in ordine alfabetico, come in make_tab_rq2.py.

Uso: python3 make_data_rq1_rq3_seed.py [dir_output]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "rq2_multiseed_stats"))
from config import DATASETS, EXCLUDED_SEEDS
from compute_rq2_stats import discover_profiles, seed_dir_for

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "tables")
os.makedirs(OUT, exist_ok=True)


def paper_names(profile_dirs):
    unb = sorted(p for p in profile_dirs if p.startswith("unbalanced"))
    assert len(unb) == 2 and "uniform" in profile_dirs and "random" in profile_dirs, profile_dirs
    return {"uniform": "uniform", "random": "random", unb[0]: "unbalanced_v1", unb[1]: "unbalanced_v2"}


acc_rows, mse_rows = [], []
for dp in DATASETS:
    seeds = [42] + [s for s in dp.other_seeds if s not in EXCLUDED_SEEDS.get(dp.name, [])]
    profile_dirs = discover_profiles(dp.seed42_dir)
    names = paper_names(profile_dirs)
    for pdir in profile_dirs:
        for seed in seeds:
            fp = seed_dir_for(dp, seed) / f"results_{pdir}_sample_size_50.csv"
            df = pd.read_csv(fp)
            assert len(df) == 30, f"{fp}: {len(df)} righe invece di 30"
            base = dict(dataset=dp.name, profile=names[pdir], profile_dir=pdir, seed=seed, n_rep=len(df))
            acc_rows.append(dict(base, true_acc=df.true_acc.mean()))
            for k in (1, 2, 3):
                mse_rows.append(dict(base, strategy=k, mse=((df[f"acc_{k}"] - df.true_acc) ** 2).mean()))

acc = pd.DataFrame(acc_rows)
mse = pd.DataFrame(mse_rows)
assert len(acc) == 96 and len(mse) == 288, (len(acc), len(mse))
acc.to_csv(os.path.join(OUT, "rq1_acc_seed.csv"), index=False)
mse.to_csv(os.path.join(OUT, "rq3_mse_seed.csv"), index=False)
print(f"scritti rq1_acc_seed.csv ({len(acc)} righe) e rq3_mse_seed.csv ({len(mse)} righe) in {OUT}")

ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]
PROF = ["uniform", "random", "unbalanced_v1", "unbalanced_v2"]

# RQ1: Delta come in tab:delta (massimo - minimo della media sui seed, sui tre profili non uniformi)
print("\nRQ1, Delta fra i tre profili non uniformi (media sui seed):")
for ds in ORDER:
    m = acc[(acc.dataset == ds) & (acc.profile != "uniform")].groupby("profile").true_acc.mean()
    print(f"  {ds:20s} best {m.idxmax():14s} {m.max():.3f}  worst {m.idxmin():14s} {m.min():.3f}  Delta {m.max()-m.min():.3f}")

# RQ3: miglior strategia e MSE medio sui seed, come in tab:mse
print("\nRQ3, miglior strategia e MSE (media sui seed):")
avg = mse.groupby(["dataset", "profile", "strategy"]).mse.mean().unstack()
for ds in ORDER:
    cells = [f"{avg.loc[(ds, p)].idxmin()} {avg.loc[(ds, p)].min():.2e}" for p in PROF]
    print(f"  {ds:20s} " + "   ".join(cells))

# Strategy 1 contro Strategy 2
better = (avg[1] < avg[2])
print(f"\nStrategy 1 ha MSE medio minore di Strategy 2 in {int(better.sum())}/{len(avg)} combinazioni")
print("  eccezioni:", [f"{d}/{p}" for (d, p), b in better.items() if not b])
s = mse.pivot_table(index=["dataset", "profile", "seed"], columns="strategy", values="mse")
print(f"  a livello di seed: Strategy 1 < Strategy 2 in {int((s[1] < s[2]).sum())}/{len(s)} (combinazione, seed)")
