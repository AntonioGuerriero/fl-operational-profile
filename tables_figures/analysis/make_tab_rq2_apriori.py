#!/usr/bin/env python3
"""
RQ2, a-priori version of the Method I vs Method II rule.

Why this script exists
----------------------
The rule published in the previous version of tab:rq2 compared the OBSERVED
distance of Method I (ED1, which needs the true labels of the operational data)
with the noise floor of Method II. Since Method II is unbiased, its observed
distance ED2 equals the floor up to sampling noise, so that rule compared ED1
with ED2 under another name. This script replaces it with a rule in which both
sides are computed before deployment, from the same two inputs:

  * an expected operational profile p (here: the class composition of the
    200-example observation window, which is fixed by the profile), and
  * the confusion matrix C of the model on the test set (test_set.csv),
    C[i, j] = P(predicted = j | true = i), available before deployment.

Quantities (all distances are Euclidean distances between class distributions)
------------------------------------------------------------------------------
  floor(n)      E||p_hat_II - p||: expected distance of Method II, which labels n
                examples drawn without replacement from the N = 200 window.
                Depends on p and n only. Computed by simulation.
  bias_I        ||C^T p - p||: distance between the profile and the class
                distribution the model predicts on average. Systematic part of
                the error of Method I.
  pred_ED1      E||q - p||: expected distance of Method I, where q is the predicted
                class distribution of the window. Each of the n_i window examples
                of class i receives a prediction drawn from row i of C, so this is
                bias_I plus the noise of predicting a finite window. Computed by
                simulation. It is the like-for-like counterpart of floor(50):
                both are expected distances of a method from the true profile.
  pred          'I' if pred_ED1 < floor(50) else 'II'      (the a-priori rule)
  n_star        smallest budget n on a grid of step 10 such that
                floor(n) < pred_ED1: labels Method II would need to overtake I.

Observed quantities, used ONLY to grade the prediction, never as its input
--------------------------------------------------------------------------
  ED1_obs, ED2_obs   recomputed from the raw files and checked against the
                     results_*_sample_size_50.csv files of the campaign.
  obs, p, seeds      outcome of the seed-level paired t-test, from
                     rq2_multiseed_stats/results/rq2_stats_seedlevel.csv.

Inputs
  argv[1]  package root
  argv[2]  output folder
  argv[3]  stats_all.csv from stats_all.py (effect size and adjusted p); default argv[2]/stats_all.csv
Outputs
  rq2_apriori_seed.csv   one row per (dataset, profile, seed)       (96 rows)
  rq2_apriori.csv        one row per (dataset, profile)             (20 rows)
  tab_rq2_apriori.tex    the table for the paper (replaces tab_rq2_unified.tex)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
STATS = sys.argv[3] if len(sys.argv) > 3 else os.path.join(OUT, "stats_all.csv")
os.makedirs(OUT, exist_ok=True)

N_CLASSES = {"CIFAR10": 10, "FMNIST": 10, "Sentiment140": 2, "FinancialSentiment": 3, "Covertype": 7}
DATASETS = [("CIFAR10", "CIFAR10"), ("FMNIST", "FMNIST"), ("Sentiment140", "Sent. 140"),
            ("FinancialSentiment", "Fin. Sent."), ("Covertype", "Covertype")]
PROFILE_LABEL = ["uniform", "random", "unb.~v1", "unb.~v2"]
N_WINDOW, N_LABEL, N_REPS = 200, 50, 30
GRID = list(range(10, N_WINDOW + 1, 10))
S_FLOOR, S_ED1 = 20000, 5000          # simulation sizes
RNG = np.random.default_rng(20261118)  # fixed: the table is reproducible bit for bit

det = pd.read_csv(f"{ROOT}/rq2_multiseed_stats/results/rq2_seed_detail.csv")
sts = pd.read_csv(f"{ROOT}/rq2_multiseed_stats/results/rq2_stats_seedlevel.csv")
assert len(det) == 96 and len(sts) == 20


def profiles_of(ds):
    """uniform, random, then the two unbalanced profiles in alphabetical order = v1, v2."""
    p = sorted(det[det.dataset == ds].profile.unique())
    unb = [x for x in p if x.startswith("unbalanced")]
    assert len(unb) == 2, f"{ds}: expected 2 unbalanced profiles, found {unb}"
    return ["uniform", "random"] + unb


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def floor_curve(labels, K):
    """E||p_hat - p|| for every n in GRID (and n = 50), sampling without replacement."""
    p = np.bincount(labels, minlength=K) / len(labels)
    out = {}
    for n in sorted(set(GRID) | {N_LABEL}):
        if n >= len(labels):
            out[n] = 0.0
            continue
        draws = np.array([np.bincount(RNG.choice(labels, n, replace=False), minlength=K)
                          for _ in range(S_FLOOR)]) / n
        out[n] = float(np.linalg.norm(draws - p, axis=1).mean())
    return out


def expected_ed1(counts, C):
    """E||q - p|| when the n_i examples of class i get predictions drawn from row i of C."""
    K = len(counts)
    p = counts / counts.sum()
    q = np.zeros((S_ED1, K))
    for i in range(K):
        if counts[i] > 0:
            q += RNG.multinomial(int(counts[i]), C[i], size=S_ED1)
    q /= counts.sum()
    return float(np.linalg.norm(q - p, axis=1).mean())


seed_rows, floors = [], {}
for ds, _ in DATASETS:
    K = N_CLASSES[ds]
    for pf in profiles_of(ds):
        g = det[(det.dataset == ds) & (det.profile == pf)]
        assert len(g) == (4 if ds == "Covertype" else 5), f"{ds}/{pf}: {len(g)} seeds"
        for _, r in g.iterrows():
            res_csv = os.path.join(ROOT, r.source_dir)
            ops_dir = os.path.dirname(res_csv)              # .../operational_samples
            seed_dir = os.path.dirname(ops_dir)
            test = pd.read_csv(os.path.join(seed_dir, "test_set.csv"))
            C = np.zeros((K, K))
            np.add.at(C, (test.actual.values, test.predicted.values), 1)
            assert (C.sum(1) > 0).all(), f"{ds}/{pf}/seed {r.seed}: a class is absent from the test set"
            C = C / C.sum(1, keepdims=True)

            res = pd.read_csv(res_csv)
            assert len(res) == N_REPS
            ed1_obs, counts0 = [], None
            for i in range(N_REPS):
                op = pd.read_csv(os.path.join(ops_dir, pf, f"op_sample_set_{i}.csv"))
                assert len(op) == N_WINDOW
                counts = np.bincount(op.label.values, minlength=K)
                # the window composition is fixed by the profile: identical in every repetition
                assert counts0 is None or (counts == counts0).all(), f"{ds}/{pf}: window changes across reps"
                counts0 = counts
                p = counts / N_WINDOW
                q = np.bincount(op.predicted.values, minlength=K) / N_WINDOW
                ed1_obs.append(dist(q, p))
            # our recomputation must coincide with the campaign's own results
            assert np.allclose(ed1_obs, res.ED_1.values, atol=1e-12), f"{ds}/{pf}/seed {r.seed}: ED1 mismatch"
            assert abs(np.mean(ed1_obs) - r.mean_ED1) < 1e-12
            assert abs(res.ED_2.mean() - r.mean_ED2) < 1e-12

            if (ds, pf) not in floors:
                lab = np.repeat(np.arange(K), counts0)
                floors[(ds, pf)] = floor_curve(lab, K)
            p = counts0 / N_WINDOW
            seed_rows.append(dict(dataset=ds, profile=pf, seed=int(r.seed),
                                  bias_I=dist(C.T @ p, p), pred_ED1=expected_ed1(counts0, C),
                                  ED1_obs=float(np.mean(ed1_obs)), ED2_obs=float(res.ED_2.mean())))

sd = pd.DataFrame(seed_rows)
assert len(sd) == 96
sd.to_csv(f"{OUT}/rq2_apriori_seed.csv", index=False)


_st = pd.read_csv(STATS)
_st = _st[_st.family == "RQ2 ED1 - ED2"].set_index("setting")
assert len(_st) == 20, f"{STATS}: expected 20 RQ2 rows"


def _adj(ds, pf, p_raw):
    r = _st.loc[f"{ds}/{pf}"]
    assert abs(r.p - p_raw) < 1e-12, f"{ds}/{pf}: p in stats_all.csv differs from rq2_stats_seedlevel.csv"
    return dict(p_adj=float(r.p_adj), PS=float(r.PS))


def n_star(err, curve):
    for n in GRID:
        if curve[n] < err:
            return n
    return None


rows = []
for ds, ds_lab in DATASETS:
    for pf, pf_lab in zip(profiles_of(ds), PROFILE_LABEL):
        g = sd[(sd.dataset == ds) & (sd.profile == pf)]
        s = sts[(sts.dataset == ds) & (sts.profile == pf)].iloc[0]
        fl = floors[(ds, pf)]
        pred_ed1 = g.pred_ED1.mean()
        seeds_pred_ok = int(((g.pred_ED1 < fl[N_LABEL]).map({True: "I", False: "II"}) == s.winner).sum())
        rows.append(dict(
            dataset=ds, profile=pf, ds_lab=ds_lab, pf_lab=pf_lab, n_seeds=len(g),
            bias_I=g.bias_I.mean(), pred_ED1=pred_ed1, pred_ED1_se=g.pred_ED1.std(ddof=1) / np.sqrt(len(g)),
            floor=fl[N_LABEL],
            pred="I" if pred_ed1 < fl[N_LABEL] else "II",
            pred_bias_only="I" if g.bias_I.mean() < fl[N_LABEL] else "II",
            seeds_pred_ok=seeds_pred_ok,
            n_star=n_star(pred_ed1, fl), n_star_obs=n_star(g.ED1_obs.mean(), fl),
            ED1_obs=g.ED1_obs.mean(), ED2_obs=g.ED2_obs.mean(),
            obs=s.winner, p_value=s.p_value, significant=bool(s.significant),
            **_adj(ds, pf, s.p_value),
            seeds_obs=s.seeds_agreeing,
        ))
df = pd.DataFrame(rows)
assert len(df) == 20
df["correct"] = df.pred == df.obs
df.to_csv(f"{OUT}/rq2_apriori.csv", index=False)

# consistency with the frozen partB table, kept only as a cross-check
prb_path = f"{ROOT}/experiments/analisi/partB_bias_variance_table.csv"
if os.path.exists(prb_path):
    prb = pd.read_csv(prb_path).set_index(["dataset", "profile"])
    d_floor = max(abs(r.floor - prb.loc[(r.dataset, r.profile), "floor_n50"]) for r in df.itertuples())
    d_nstar = sum(int(r.n_star_obs != prb.loc[(r.dataset, r.profile), "n_required_for_II_to_win"])
                  for r in df.itertuples())
else:
    d_floor, d_nstar = float("nan"), -1


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{RQ2. A-priori comparison between Method I and Method II, and observed outcome.}",
     r"\label{tab:rq2}",
     r"\footnotesize\setlength{\tabcolsep}{2.5pt}",
     r"\resizebox{\textwidth}{!}{%",
     r"\begin{tabular}{ll|cccc|cc||cc|cccc}",
     r" & & \multicolumn{6}{c||}{\textbf{A priori (before deployment)}} & "
     r"\multicolumn{6}{c}{\textbf{Observed (true labels)}} \\",
     r"\textbf{Dataset} & \textbf{Profile} & $\mathit{bias}_I$ & $\widehat{ED}_1$ & $SE$ & "
     r"\textbf{floor} & \textbf{Pred.} & $n^{\star}$ & $ED_1$ & $ED_2$ & \textbf{Obs.} & \textbf{PS} & $p_{adj}$ & "
     r"\textbf{seeds} \\", r"\midrule"]
prev = None
for r in df.itertuples():
    if prev is not None and r.ds_lab != prev:
        L.append(r"\midrule")
    name = r.ds_lab if r.ds_lab != prev else ""
    prev = r.ds_lab
    pred = r.pred if r.correct else r"\textbf{%s}" % r.pred
    obs = r.obs if r.correct else r"\textbf{%s}" % r.obs
    L.append(f"{name} & {r.pf_lab} & {r.bias_I:.3f} & {r.pred_ED1:.3f} & {r.pred_ED1_se:.4f} & "
             f"{r.floor:.3f} & {pred} & {r.n_star} & {r.ED1_obs:.3f} & {r.ED2_obs:.3f} & {obs} & "
             f"{r.PS:.2f} & {fmt_p(r.p_adj)} & {r.seeds_obs} \\\\")
L += [r"\end{tabular}}", r"\end{table*}"]
open(f"{OUT}/tab_rq2_apriori.tex", "w").write("\n".join(L) + "\n")

print(f"written {OUT}/tab_rq2_apriori.tex, rq2_apriori.csv, rq2_apriori_seed.csv")
print(f"  a-priori rule (expected distances) correct : {int(df.correct.sum())}/20")
print(f"  a-priori rule (bias only)          correct : {int((df.pred_bias_only == df.obs).sum())}/20")
print(f"  seed-level predictions correct             : {int(df.seeds_pred_ok.sum())}/{int(df.n_seeds.sum())}")
print(f"  corr(pred_ED1, ED1_obs) over 20 cells      : {np.corrcoef(df.pred_ED1, df.ED1_obs)[0, 1]:.3f}")
print(f"  max |ED2_obs - floor|                      : {(df.ED2_obs - df.floor).abs().max():.4f}")
print(f"  max |floor - frozen partB floor|           : {d_floor:.4f}")
print(f"  published n* reproduced from observed ED1  : {20 - d_nstar}/20")
for r in df[~df.correct].itertuples():
    print(f"  mismatch: {r.dataset}/{r.profile}: pred_ED1={r.pred_ED1:.4f} floor={r.floor:.4f} "
          f"ED1_obs={r.ED1_obs:.4f} obs={r.obs} (p={r.p_value:.3f}, seeds {r.seeds_obs}, "
          f"seed-level predictions correct {r.seeds_pred_ok}/{r.n_seeds})")
print(f"  n* range (a priori)                        : {df.n_star.min()}-{df.n_star.max()}")
