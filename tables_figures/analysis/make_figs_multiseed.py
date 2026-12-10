#!/usr/bin/env python3
"""
Figure multi-seed di RQ1-RQ3 (45 PDF: 5 dataset x [1 accuracy_barplot + 4 boxplot ED + 4 barplot MSE]).

Aggrega sui seed i grafici dei plots.py di ciascun dataset
(experiments/<dataset>/operational_samples/plots.py). check_figs_multiseed.py confronta le
figure prodotte con quelle in figs/<dataset>/ entro la risoluzione di lettura della geometria
dei PDF.

Regole di aggregazione:
  <profilo>_boxplot.pdf       pool diretto dei valori grezzi ED_1 e ED_2 di tutti i seed
                              (nessuna media prima del box); testo "True Accuracy (avg)" =
                              media dei true_acc del pool.
  accuracy_barplot.pdf        barra = media delle medie per seed della true accuracy,
                              barra d'errore = deviazione standard FRA i seed. Linea
                              "Test Acc" = media sui seed dell'accuratezza sul test set
                              (test_set.csv, arrotondata a 3 decimali); linea "Fed. Eval Acc" =
                              federated evaluation dell'ultimo round, media sui seed, letta da
                              experiments/analisi/fed_eval_metrics.csv.
  est_acc_<profilo>_barplot   MSE di ciascuna strategia calcolato per seed sulle sue 30
                              ripetizioni; barra = media dei MSE per seed, barra d'errore =
                              deviazione standard fra i seed; in arancione la strategia
                              con MSE medio minimo.

Seed e cartelle: da rq2_multiseed_stats/config.py (Covertype senza il seed 3, degenere).
Nessun seed e nessun numero di ripetizioni sono scritti qui: l'assert finale controlla che
ogni combinazione abbia 150 ripetizioni (120 per Covertype).

Uso: python3 make_figs_multiseed.py [dir_output]     (default: <radice>/figs_generated)
     Non scrive mai in figs/.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rq2_multiseed_stats"))   # prima di ogni altro 'config'
from config import DATASETS, EXCLUDED_SEEDS
from compute_rq2_stats import discover_profiles, seed_dir_for

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figs_generated")
assert os.path.abspath(OUT) != os.path.join(ROOT, "figs") and \
    not os.path.abspath(OUT).startswith(os.path.join(ROOT, "figs") + os.sep), \
    "l'output non deve stare in figs/: finche' la verifica non passa le figure del paper non si toccano"

FIG_DIR = {"CIFAR10": "cifar_10", "FMNIST": "fmnist", "Sentiment140": "sentiment",
           "FinancialSentiment": "financial_sentiment", "Covertype": "covertype"}
# "Fed. Eval Acc" (linea verde di accuratezza_barplot) = federated evaluation di Flower all'ultimo round:
# media pesata (pesi = num_examples) delle valutazioni dei client sulle proprie partizioni. NON e'
# l'accuratezza sul test set centralizzato. fed_eval_metrics.csv la contiene, calcolata
# valutando i pesi del round 5 sulle partizioni dei client; ogni run nuova la scrive in
# fed_eval_metrics.csv nella propria cartella del seed.
FED_EVAL_CSV = os.path.join(ROOT, "experiments", "analisi", "fed_eval_metrics.csv")
FED_EVAL_ROUND = 5
EXPECTED_ROWS = {"Covertype": 120}          # 4 seed x 30; tutti gli altri 150 = 5 x 30
DEFAULT_ROWS = 150
SD_DDOF = 1                                  # deviazione standard campionaria fra seed
BAR_LABELS = ["uniform", "random", "unbalanced\nv1", "unbalanced\nv2"]


def ordered_profiles(seed42_dir):
    found = discover_profiles(seed42_dir)
    unb = sorted(p for p in found if p.startswith("unbalanced"))
    assert len(found) == 4 and "uniform" in found and "random" in found and len(unb) == 2, found
    return ["uniform", "random"] + unb


def load(dp):
    """{profilo: [DataFrame per seed]} e lista dei seed usati."""
    # Ordine dei seed = quello di config.py (42, poi gli altri). Non e' un parametro di stile: in un pool
    # di valori grezzi e in una media/sd fra seed l'ordine non e' osservabile; cambia solo l'ordine in
    # cui matplotlib disegna gli outlier sovrapposti (rendering identico a meno di 1/255 su pochi byte).
    seeds = [42] + [s for s in dp.other_seeds if s not in EXCLUDED_SEEDS.get(dp.name, [])]
    data = {}
    for pf in ordered_profiles(dp.seed42_dir):
        data[pf] = [pd.read_csv(seed_dir_for(dp, s) / f"results_{pf}_sample_size_50.csv") for s in seeds]
    test_acc = []
    for s in seeds:
        t = pd.read_csv(seed_dir_for(dp, s).parent / "test_set.csv")
        test_acc.append(float((t["actual"] == t["predicted"]).mean()))
    return seeds, data, test_acc


def fed_eval_line(dataset, seeds):
    """Media sui seed della federated evaluation all'ultimo round, a 3 decimali."""
    t = pd.read_csv(FED_EVAL_CSV)
    t = t[(t.dataset == dataset) & (t["round"] == FED_EVAL_ROUND) & (t.metric == "accuracy")]
    assert sorted(t.seed) == sorted(seeds), f"{dataset}: seed in {FED_EVAL_CSV} {sorted(t.seed)} invece di {sorted(seeds)}"
    return round(float(t.value.mean()), 3)


def boxplot(df, true_acc_avg, path):
    plt.figure(figsize=(8, 6))
    plt.boxplot([df["ED_1"], df["ED_2"]], tick_labels=["I", "II"])
    plt.ylabel("Euclidean Distance", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    # Posizione e corpo dell'annotazione misurati sui PDF pubblicati (non recuperati): linea di base a
    # 1.03 dell'altezza dell'asse, bordo destro a 0.98 della larghezza, 18 pt. Nei plots.py a seed
    # singolo era invece a 1.06 x il massimo dei dati, 20 pt.
    plt.gca().text(0.98, 1.03, f"True Accuracy (avg) = {true_acc_avg:.3f}", transform=plt.gca().transAxes,
                   horizontalalignment="right", verticalalignment="baseline", fontsize=18)
    plt.savefig(path, format="pdf", bbox_inches="tight")
    plt.close()


def accuracy_barplot(mean, sd, test_line, fed_line, path):
    plt.figure(figsize=(7, 5))
    plt.bar(BAR_LABELS, mean, yerr=sd, capsize=5, color="white", edgecolor="black")
    plt.axhline(y=test_line, color="red", linestyle="--", linewidth=2, label=f"Test Acc = {test_line:.3f}")
    plt.axhline(y=fed_line, color="green", linestyle="-", linewidth=2, label=f"Fed. Eval Acc = {fed_line:.3f}")
    plt.ylim(0, max(max(np.add(mean, sd)), test_line, fed_line) + 0.1)
    plt.ylabel("Average Accuracy", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(loc="lower right", fontsize=13)     # 13 pt come nei PDF pubblicati (15 in plots.py)
    plt.savefig(path, format="pdf", bbox_inches="tight")
    plt.close()


def mse_barplot(mean, sd, path):
    colors = ["white"] * 3
    colors[int(np.argmin(mean))] = "orange"
    plt.figure(figsize=(7, 5))
    plt.bar(["1", "2", "3"], mean, yerr=sd, capsize=5, color=colors, edgecolor="black")
    plt.ylim(0, max(np.add(mean, sd)) * 1.05)
    plt.ylabel("Mean Squared Error", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    ax = plt.gca()
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    plt.savefig(path, format="pdf", bbox_inches="tight")
    plt.close()


def main():
    n_written = 0
    for dp in DATASETS:
        seeds, data, test_acc = load(dp)
        want = EXPECTED_ROWS.get(dp.name, DEFAULT_ROWS)
        out_dir = os.path.join(OUT, FIG_DIR[dp.name])
        os.makedirs(out_dir, exist_ok=True)
        acc_mean, acc_sd = [], []
        for pf, frames in data.items():
            pooled = pd.concat(frames, ignore_index=True)
            assert len(pooled) == want, f"{dp.name}/{pf}: {len(pooled)} righe invece di {want}"
            assert all(len(f) == 30 for f in frames), f"{dp.name}/{pf}: ogni seed deve avere 30 ripetizioni"
            boxplot(pooled, pooled["true_acc"].mean(), os.path.join(out_dir, f"{pf}_boxplot.pdf"))
            per_seed = np.array([f["true_acc"].mean() for f in frames])
            acc_mean.append(per_seed.mean())
            acc_sd.append(per_seed.std(ddof=SD_DDOF))
            mse = np.array([[((f[f"acc_{k}"] - f["true_acc"]) ** 2).mean() for k in (1, 2, 3)] for f in frames])
            mse_barplot(mse.mean(axis=0), mse.std(axis=0, ddof=SD_DDOF), os.path.join(out_dir, f"est_acc_{pf}_barplot.pdf"))
            n_written += 2
        # La linea "Test Acc" e' tracciata al valore arrotondato a 3 decimali, come nelle figure pubblicate (non alla media esatta,
        # che differisce di meno di 5e-4): round(media sui seed, 3) lo riproduce per tutti e cinque.
        accuracy_barplot(acc_mean, acc_sd, round(float(np.mean(test_acc)), 3), fed_eval_line(dp.name, seeds),
                         os.path.join(out_dir, "accuracy_barplot.pdf"))
        n_written += 1
        print(f"{dp.name:20s} seed {seeds}  righe per combinazione {want}  ok")
    assert n_written == 45, n_written
    print(f"scritti {n_written} PDF in {OUT}")


if __name__ == "__main__":
    main()
