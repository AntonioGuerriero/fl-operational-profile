#!/usr/bin/env python3
"""
Genera tab:delta (RQ1) e tab:mse (RQ3) dai dati per seed, invece di trascriverli.

Due ragioni per rigenerarle. La prima e' di precisione: le celle di tab:mse erano
arrotondate a due cifre significative e scritte con tre, suggerendo una precisione
che il calcolo non ha. La seconda e' di sostanza: la strategia migliore di una
cella e' scelta sulla media dei seed, e in alcune celle la maggioranza dei seed
sceglie una strategia diversa. Il paper riporta altrove, per ogni confronto,
quanti seed concordano con l'esito; queste due tabelle non lo facevano.

tab:delta  dataset, profilo migliore, profilo peggiore, Delta, deviazione standard
           del Delta fra i seed. Il Delta e' calcolato per seed sulla coppia di
           profili scelta dalle medie, cosi' la dispersione e' quella della
           quantita' effettivamente riportata. Esclude il profilo uniform, come il
           testo di RQ1. Se due profili distano meno della precisione mostrata,
           sono elencati entrambi.

tab:mse    per ogni dataset e profilo, la strategia con la MSE media piu' bassa,
           quanti seed la scelgono individualmente, e la MSE media.

Uso: python3 make_tab_rq1_rq3.py rq1_acc_seed.csv rq3_mse_seed.csv [dir_output]
"""
import sys
import numpy as np
import pandas as pd

A, M = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]
LAB = dict(zip(ORDER, ["CIFAR10", "FMNIST", "Sent. 140", "Fin. Sent.", "Covertype"]))
PROF = ["uniform", "random", "unbalanced_v1", "unbalanced_v2"]
PTEX = {"random": "random", "unbalanced_v1": "unbalanced\\_v1", "unbalanced_v2": "unbalanced\\_v2"}
DIGITS = 3  # cifre decimali mostrate per il Delta

acc = pd.read_csv(A)
mse = pd.read_csv(M)
assert len(acc) == 96 and len(mse) == 288, (len(acc), len(mse))
assert set(acc.profile) == set(PROF) and sorted(mse.strategy.unique()) == [1, 2, 3]

# ------------------------------------------------------------------ tab:delta
rows = []
for ds in ORDER:
    g = acc[(acc.dataset == ds) & (acc.profile != "uniform")]
    piv = g.pivot(index="seed", columns="profile", values="true_acc")
    assert piv.notna().all().all(), f"{ds}: celle mancanti"
    mu = piv.mean()
    best = mu.idxmax()
    # profili peggiori: tutti quelli indistinguibili alla precisione mostrata
    lo = mu.min()
    worst = [p for p in mu.index if round(mu[p], DIGITS) == round(lo, DIGITS)]
    ref = mu[worst].idxmin()
    d = piv[best] - piv[ref]
    rows.append(dict(dataset=ds, best=best, worst=" / ".join(sorted(worst)),
                     delta=float(d.mean()), sd=float(d.std(ddof=1)), n=len(d)))
dl = pd.DataFrame(rows)

L = [r"\begin{table}[]", r"\centering",
     r"\caption{RQ1. Difference between the operational profile yielding the highest "
     r"accuracy and the one yielding the lowest, over the three non-uniform profiles. "
     r"$\Delta$ is the mean over the seeds of the per-seed difference, and $sd$ its "
     r"standard deviation across them. Where two profiles are indistinguishable at the "
     r"precision shown, both are listed.}",
     r"\label{tab:delta}",
     r"\begin{tabular}{c||c|c|c|c}", "",
     r"{\textbf{Dataset}}    & {\textbf{Best profile}}  & {\textbf{Worst profile}} "
     r"& \textbf{$\Delta$} & \textbf{$sd$} \\ \midrule"]
for _, r in dl.iterrows():
    w = " / ".join(PTEX[x] for x in r.worst.split(" / "))
    L.append(f"{LAB[r.dataset]:10s} & {PTEX[r.best]} & {w} & {r.delta:.3f} & {r.sd:.3f} \\\\")
L += [r"\end{tabular}", r"\end{table}"]
open(f"{OUT}/tab_delta.tex", "w").write("\n".join(L) + "\n")

# -------------------------------------------------------------------- tab:mse
cells = {}
minority = []
for ds in ORDER:
    for pf in PROF:
        g = mse[(mse.dataset == ds) & (mse.profile == pf)]
        piv = g.pivot(index="seed", columns="strategy", values="mse")
        assert piv.notna().all().all(), f"{ds}/{pf}: celle mancanti"
        b = int(piv.mean().idxmin())
        agree = int((piv.idxmin(axis=1) == b).sum())
        cells[(ds, pf)] = (b, agree, len(piv), float(piv.mean()[b]))
        if agree * 2 <= len(piv):
            minority.append((ds, pf, b, agree, len(piv), int(piv.idxmin(axis=1).mode()[0])))

NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
assert len(minority) in NUM, f"{len(minority)} celle di minoranza: aggiornare la caption a mano"
L = [r"\begin{table*}[]", r"\centering",
     r"\caption{RQ3. Best strategy and corresponding mean squared error, per dataset "
     r"and operational profile. Each MSE is the mean of the per-seed estimates, each "
     r"computed over thirty repetitions; for \textit{Covertype} the mean excludes the "
     r"degenerate seed. The figure in brackets is the number of seeds that individually "
     r"select the same strategy, and it is at or below half in " + NUM[len(minority)] +
     f" of the {len(cells)} cells." + r"}",
     r"\label{tab:mse}",
     r"\begin{tabular}{c|cc|cc|cc|cc}",
     r" & \multicolumn{2}{|c|}{\textbf{Uniform}} & \multicolumn{2}{c|}{\textbf{Random}} "
     r"& \multicolumn{2}{c|}{\textbf{Unbalanced\_v1}} & \multicolumn{2}{c}{\textbf{Unbalanced\_v2}} \\",
     r"\textbf{Dataset} & \textbf{Best} & \textbf{MSE} & \textbf{Best} & \textbf{MSE} "
     r"& \textbf{Best} & \textbf{MSE} & \textbf{Best} & \textbf{MSE} \\",
     r"\midrule"]
for ds in ORDER:
    c = []
    for pf in PROF:
        b, ag, n, v = cells[(ds, pf)]
        c.append(f"{b} ({ag}/{n}) & {v:.2e}")
    L.append(f"{LAB[ds]:10s} & " + " & ".join(c) + r" \\")
L += [r"\end{tabular}", r"\end{table*}"]
open(f"{OUT}/tab_mse.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------- controlli
best = pd.Series({k: v[0] for k, v in cells.items()})
print("tab:delta")
for _, r in dl.iterrows():
    print(f"    {LAB[r.dataset]:12s} {r.best:14s} contro {r.worst:28s} "
          f"{r.delta:.3f} +- {r.sd:.3f}")
print(f"\ntab:mse: strategia migliore per media -- S3 {(best == 3).sum()}, "
      f"S1 {(best == 1).sum()}, S2 {(best == 2).sum()} su {len(best)}")
s3u = sum(1 for pf in ["unbalanced_v1", "unbalanced_v2"] for ds in ORDER if cells[(ds, pf)][0] == 3)
print(f"    sui dieci profili sbilanciati: S3 {s3u}, S1 {10 - s3u}")
print(f"\ncelle in cui la media sceglie una strategia che meta' o meno dei seed sceglie: "
      f"{len(minority)}/20")
for ds, pf, b, ag, n, vote in minority:
    print(f"    {LAB[ds]:12s} {pf:15s} media S{b}, concordi {ag}/{n}, i seed voterebbero S{vote}")
s12 = [(ds, pf) for ds in ORDER for pf in PROF
       if mse[(mse.dataset == ds) & (mse.profile == pf) & (mse.strategy == 1)].mse.mean()
       >= mse[(mse.dataset == ds) & (mse.profile == pf) & (mse.strategy == 2)].mse.mean()]
print(f"\nStrategy 1 ha MSE media piu' bassa di Strategy 2 in {20 - len(s12)}/20 combinazioni")
print(f"    eccezioni: {s12}")
print(f"\nscritti {OUT}/tab_delta.tex e {OUT}/tab_mse.tex")
