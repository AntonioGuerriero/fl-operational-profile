#!/usr/bin/env python3
"""
RQ5. Quanto costa, e dove costa, adattare un nodo.

Per ogni combinazione di dataset e profilo riporta il guadagno locale, la
variazione di accuratezza dello stesso modello adattato sul test set
centralizzato, e il rapporto fra i due: quanti punti di accuratezza sulla
popolazione il nodo cede per ogni punto che guadagna sul proprio traffico. Un
rapporto negativo significa che migliora su entrambi i fronti.

Entrambe le quantita' sono medie delle medie per seed, coerentemente con il
resto del paper: il seed e' l'unita' di replicazione, le trenta ripetizioni
dentro un seed misurano lo stesso modello.

Uso: python3 make_tab_rq5_cost.py v3.csv [dir_output]
"""
import sys
import numpy as np
import pandas as pd

V3 = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]
LAB = dict(zip(ORDER, ["CIFAR10", "FMNIST", "Sent. 140", "Fin. Sent.", "Covertype"]))
PLAB = {"random": "random", "unbalanced_v1": "unbal. v1", "unbalanced_v2": "unbal. v2"}

d = pd.read_csv(V3)
assert len(d) == 6480 and sorted(d.arm.unique()) == ["A0", "A1", "A2"]
a2 = d[d.arm == "A2"]

rows = []
for ds in ORDER:
    for pf in ["random", "unbalanced_v1", "unbalanced_v2"]:
        g = a2[(a2.dataset == ds) & (a2.profile == pf)]
        assert len(g) in (120, 150), f"{ds}/{pf}: {len(g)} righe"
        loc = g.groupby("seed").true_acc_diff.mean().mean() * 100
        tst = g.groupby("seed").test_acc_diff.mean().mean() * 100
        rows.append(dict(dataset=ds, profile=pf, local=loc, test=tst, ratio=-tst / loc))
t = pd.DataFrame(rows)
assert len(t) == 15 and (t.local > 0).all(), "il guadagno locale deve essere positivo ovunque"

free = t[t.dataset.isin(["CIFAR10", "FMNIST", "Sentiment140"])]
cost = t[t.dataset.isin(["FinancialSentiment", "Covertype"])]
print(f"rapporto sui tre dataset a basso disallineamento: da {free.ratio.min():+.2f} "
      f"a {free.ratio.max():+.2f}")
print(f"rapporto sugli altri due, dove e' positivo: da {cost[cost.ratio > 0].ratio.min():.2f} "
      f"a {cost[cost.ratio > 0].ratio.max():.2f}  ({(cost.ratio > 0).sum()} combinazioni su 6)")
print("combinazioni in cui migliorano entrambe le misure:")
for _, r in t[t.ratio < 0].iterrows():
    print(f"    {LAB[r.dataset]:12s}{r.profile:15s} locale {r.local:+.2f}  test set {r.test:+.2f}")

L = [r"\begin{table}[t]", r"\centering",
     r"\caption{RQ5. What adaptation costs, per combination of dataset and operational "
     r"profile. $\Delta$ local is the gain on the node's own traffic, $\Delta$ test the "
     r"change in the same adapted model's accuracy on the centralized test set, both in "
     r"percentage points and averaged over the seeds. The last column is their ratio: the "
     r"accuracy on the population the node gives up for each point it gains locally. A "
     r"negative ratio means that both improve.}",
     r"\label{tab:rq5cost}", r"\small",
     r"\begin{tabular}{llrrr}", r"\toprule",
     r"Dataset & Profile & $\Delta$ local & $\Delta$ test & Given up per point \\",
     r"\midrule"]
for ds in ORDER:
    for i, (_, r) in enumerate(t[t.dataset == ds].iterrows()):
        name = LAB[ds] if i == 0 else ""
        L.append(f"{name} & {PLAB[r.profile]} & {r.local:+.2f} & {r.test:+.2f} "
                 f"& {r.ratio:+.2f} \\\\")
    if ds != ORDER[-1]:
        L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{OUT}/tab_rq5_cost.tex", "w").write("\n".join(L) + "\n")
t.to_csv(f"{OUT}/rq5_cost_table.csv", index=False)
print(f"\nscritti tab_rq5_cost.tex e rq5_cost_table.csv ({len(t)} combinazioni)")
