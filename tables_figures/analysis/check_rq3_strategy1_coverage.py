#!/usr/bin/env python3
"""
Composizione in classi VERE del campione di Strategy 1 (RQ1-RQ3), FMNIST.

profiles_evaluation.py non salva i campioni, solo le accuratezze. Questo script
rigioca il flusso RNG globale dello script originale (np.random.seed(seed), poi
per ogni profilo e per ogni ripetizione: le scelte di sample_according_op per
Strategy 1, poi df.sample per Strategy 2) sugli stessi op_sample_set_<i>.csv, e
verifica che acc_1 coincida ESATTAMENTE con quello salvato in
results_<profilo>_sample_size_50.csv: se coincide, il campione ricostruito e'
quello vero. Poi riporta, per classe vera, quanti esempi riceve Strategy 1 e
quanti Strategy 2 (campione uniforme senza reinserimento).

Strategy 1 = quote intere per classe PREDETTA, int(50 * frequenza stimata),
troncamento senza minimo per classe e senza ridistribuzione del resto: il
campione ha meno di 50 esempi e una classe con frequenza stimata < 0.02 riceve
zero esempi. Specifico di FMNIST solo per i percorsi e l'ordine dei profili; la
funzione e' identica nei cinque dataset.

Uso: python3 check_rq3_strategy1_coverage.py
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments", "test_fmnist")
PROFILES = ["uniform", "random", "unbalanced_0to4", "unbalanced_5to9"]  # ordine di profiles_evaluation.py
SEEDS = (42, 1, 2, 3, 4)
RANDOM_TRUE = [.05, .01, .23, .05, .18, .05, .08, .05, .20, .10]


def sample_according_op(predicted, actual, total_size, pcts):
    """Copia di profiles_evaluation.py, senza il solo assert sulle percentuali."""
    xs, ys = [], []
    for label, pct in pcts.items():
        n = int(total_size * pct)
        idx = np.where(predicted == label)[0]
        ch = np.random.choice(idx, size=n, replace=False)
        xs.append(predicted[ch])
        ys.append(actual[ch])
    x, y = np.concatenate(xs), np.concatenate(ys)
    ind = np.arange(len(x))
    np.random.shuffle(ind)
    return x[ind], y[ind]


rows = []
for seed in SEEDS:
    base = os.path.join(ROOT, "rerun_multiseed", f"seed_{seed}", "operational_samples")
    np.random.seed(seed)
    for pf in PROFILES:
        stored = pd.read_csv(os.path.join(base, f"results_{pf}_sample_size_50.csv"))
        for i in range(30):
            df = pd.read_csv(os.path.join(base, pf, f"op_sample_set_{i}.csv"), index_col="sample_id")
            assert (df.index == np.arange(len(df))).all(), "sample_id non posizionale"
            K = df.label.nunique()
            est = df.value_counts("predicted", normalize=True).sort_index().reindex(range(K), fill_value=0.0)
            xp, yl = sample_according_op(df["predicted"], df["label"], 50, est)
            d2 = df.sample(n=50, replace=False)
            assert abs((xp == yl).mean() - stored.acc_1[i]) < 1e-12, (seed, pf, i)
            rows.append(dict(seed=seed, profile=pf, n1=len(yl),
                             **{f"s1_{c}": int((yl == c).sum()) for c in range(K)},
                             **{f"s2_{c}": int((d2.label == c).sum()) for c in range(K)},
                             **{f"pool_{c}": int((df.label == c).sum()) for c in range(K)},
                             **{f"quota0_{c}": int(int(50 * est.iloc[c]) == 0) for c in range(K)}))
r = pd.DataFrame(rows)
K = 10
print(f"acc_1 riprodotto esattamente su {len(r)} ripetizioni (5 seed x 4 profili x 30)")
print("\nDimensione del campione di Strategy 1 (budget 50):")
print(r.groupby("profile").n1.agg(["min", "mean", "max"]).round(2).to_string())

g = r[r.profile == "random"]
t = pd.DataFrame({
    "profilo": RANDOM_TRUE,
    "S1 esempi": [g[f"s1_{c}"].mean() for c in range(K)],
    "S1 frazione": [g[f"s1_{c}"].sum() / g.n1.sum() for c in range(K)],
    "S2 esempi": [g[f"s2_{c}"].mean() for c in range(K)],
    "S1 senza": [(g[f"s1_{c}"] == 0).mean() for c in range(K)],
    "S2 senza": [(g[f"s2_{c}"] == 0).mean() for c in range(K)],
    "quota 0": [g[f"quota0_{c}"].mean() for c in range(K)]})
t.index.name = "classe"
print("\nFMNIST, profilo random, 150 ripetizioni. S1 = Strategy 1, S2 = uniforme; 'senza' = frazione di")
print("ripetizioni in cui la classe riceve zero esempi; 'quota 0' = frazione con quota intera nulla.")
print(t.round(3).to_string())

print("\nCoppie (ripetizione, classe presente nel pool) con zero esempi nel campione, su 150 ripetizioni per profilo:")
for pf, h in r.groupby("profile"):
    z1 = sum(((h[f"s1_{c}"] == 0) & (h[f"pool_{c}"] > 0)).sum() for c in range(K))
    z2 = sum(((h[f"s2_{c}"] == 0) & (h[f"pool_{c}"] > 0)).sum() for c in range(K))
    print(f"  {pf:16s} Strategy 1: {z1:4d}   uniforme: {z2:4d}")
