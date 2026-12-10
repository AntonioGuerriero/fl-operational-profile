#!/usr/bin/env python3
"""
Supplementary Table S2: Strategy 3 with the profile of Method I (as in the paper)
against Strategy 3 with the profile corrected by Black Box Shift Estimation (BBSE,
Lipton et al., ICML 2018).

What is compared
----------------
Both variants weight the same per-class test accuracies (the diagonal of the
row-normalised test-set confusion matrix C, C[i, j] = P(predicted = j | true = i)).
They differ only in the operational profile used as weights:

  S3        q, the class distribution the model predicts on the operational sample
            (Method I, "classify and count");
  S3-BBSE   the solution p of C^T p = q (least squares), projected onto the
            probability simplex, i.e. q corrected for the confusion of the model
            as measured on the test set.

For each repetition the squared error of each estimate against the true operational
accuracy is computed. The test is the one used throughout the paper: a two-sided
one-sample t-test of the per-seed differences MSE(S3) - MSE(S3-BBSE) against zero,
with Benjamini-Hochberg adjustment over the twenty settings. PS is the share of
repetitions in which S3-BBSE has the smaller squared error (ties count one half).

Inputs:   argv[1]  package root;  argv[2]  output folder
Outputs:  s3_bbse.csv      one row per (dataset, profile)
          tab_s2_bbse.tex  the table of the supplementary material
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)
E = os.path.join(ROOT, "experiments")

# dataset -> (folder, folder of seed 42 or None, seeds, number of classes, label in the table)
DS = {
    "CIFAR10": (f"{E}/test_cifar10", None, [1, 2, 3, 4, 42], 10, "CIFAR10"),
    "FMNIST": (f"{E}/test_fmnist", None, [1, 2, 3, 4, 42], 10, "FMNIST"),
    "Sentiment140": (f"{E}/sentiment/test", "rerun_v2", [1, 2, 3, 4, 42], 2, "Sent. 140"),
    "FinancialSentiment": (f"{E}/financial_sentiment/test", "rerun_v2", [1, 2, 3, 4, 42], 3, "Fin. Sent."),
    # seed 3 of Covertype produced a degenerate model and is excluded throughout the paper
    "Covertype": (f"{E}/tabular_covertype", "rerun_v2", [1, 2, 4, 42], 7, "Covertype"),
}
N_REPS = 30
PROFILE_ORDER = ["uniform", "random", "v1", "v2"]
PROFILE_LABEL = {"uniform": "uniform", "random": "random", "v1": "unb.~v1", "v2": "unb.~v2"}


def seed_dir(base, v2, s):
    return f"{base}/{v2}" if (s == 42 and v2) else f"{base}/rerun_multiseed/seed_{s}"


def proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    return np.maximum(v - (css[rho] - 1) / (rho + 1.0), 0)


def profile_key(name, all_names):
    """uniform, random, then the two unbalanced profiles in alphabetical order = v1, v2."""
    if name in ("uniform", "random"):
        return name
    unb = sorted(n for n in all_names if n not in ("uniform", "random"))
    return "v1" if name == unb[0] else "v2"


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(adj, 1.0)
    return out


rows = []
for ds, (base, v2, seeds, K, _) in DS.items():
    for s in seeds:
        d = seed_dir(base, v2, s)
        t = pd.read_csv(f"{d}/test_set.csv")
        C = np.zeros((K, K))
        np.add.at(C, (t.actual.values, t.predicted.values), 1)
        Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
        recall = np.diag(Cn)
        files = glob.glob(f"{d}/operational_samples/results_*_sample_size_50.csv")
        names = [os.path.basename(f)[len("results_"):-len("_sample_size_50.csv")] for f in files]
        for f, name in zip(files, names):
            r = pd.read_csv(f)
            for i in range(N_REPS):
                op = pd.read_csv(f"{d}/operational_samples/{name}/op_sample_set_{i}.csv")
                q = np.bincount(op.predicted, minlength=K) / len(op)
                p_bbse = proj_simplex(np.linalg.lstsq(Cn.T, q, rcond=None)[0])
                true_acc = (op.label == op.predicted).mean()
                s3 = float(q @ recall)
                assert abs(s3 - r.acc_3[i]) < 1e-9, "S3 does not match the campaign results"
                rows.append(dict(dataset=ds, seed=s, profile=profile_key(name, names), rep=i,
                                 se_s3=(s3 - true_acc) ** 2,
                                 se_bbse=(float(p_bbse @ recall) - true_acc) ** 2))
rep = pd.DataFrame(rows)

out = []
for ds in DS:
    for pr in PROFILE_ORDER:
        g = rep[(rep.dataset == ds) & (rep.profile == pr)]
        seed = g.groupby("seed")[["se_s3", "se_bbse"]].mean()
        diff = (seed.se_s3 - seed.se_bbse).values          # > 0: BBSE better
        m = diff.mean()
        rd = (g.se_s3 - g.se_bbse).values
        out.append(dict(dataset=ds, profile=pr, mse_s3=seed.se_s3.mean(), mse_bbse=seed.se_bbse.mean(),
                        ratio=seed.se_bbse.mean() / seed.se_s3.mean(),
                        PS=float(((rd > 0).sum() + 0.5 * (rd == 0).sum()) / len(rd)),
                        seeds=int((np.sign(diff) == np.sign(m)).sum()), n_seeds=len(diff),
                        p=stats.ttest_1samp(diff, 0.0).pvalue))
res = pd.DataFrame(out)
res["p_adj"] = bh(res.p)
res.to_csv(f"{OUT}/s3_bbse.csv", index=False)


def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


better = int((res.ratio < 1).sum())
lines = [r"\begin{table}[ht]", r"\centering",
         r"\caption{Strategy 3 with and without the BBSE correction of the profile.}",
         r"\label{tab:s2bbse}", r"\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"\textbf{Dataset} & \textbf{Profile} & \textbf{MSE S3} & \textbf{MSE S3-BBSE} & \textbf{ratio} & "
         r"\textbf{PS} & \textbf{seeds} & $p_{adj}$ \\", r"\midrule"]
for k, ds in enumerate(DS):
    if k:
        lines.append(r"\midrule")
    for j, pr in enumerate(PROFILE_ORDER):
        r = res[(res.dataset == ds) & (res.profile == pr)].iloc[0]
        lab = DS[ds][4] if j == 0 else ""
        cell = lambda x: f"{x * 1e3:.2f}"
        lines.append(f"{lab} & {PROFILE_LABEL[pr]} & {cell(r.mse_s3)} & {cell(r.mse_bbse)} & {r.ratio:.2f} & "
                     f"{r.PS:.2f} & {r.seeds}/{r.n_seeds} & {pf(r.p_adj)} \\\\")
lines += [r"\bottomrule", r"\multicolumn{8}{l}{\footnotesize MSE values $\times 10^{-3}$.}", r"\end{tabular}",
          r"\end{table}"]
open(f"{OUT}/tab_s2_bbse.tex", "w").write("\n".join(lines) + "\n")
print(res.round(4).to_string())
print("BBSE better in", better, "/ 20; significant after BH:", int((res.p_adj < 0.05).sum()))
