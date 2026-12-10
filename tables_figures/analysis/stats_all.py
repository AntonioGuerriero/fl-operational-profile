#!/usr/bin/env python3
"""
Every statistical test reported in the paper, recomputed in one place, with
effect sizes and a multiplicity correction.

Protocol (unchanged from the paper)
  unit of replication = the seed (5 per dataset, 4 for Covertype); repetitions
  are averaged within a seed; each test is a one-sample t-test of the per-seed
  values (or per-seed paired differences) against zero, two-sided.

Added here
  ci_low, ci_high  95% t-interval of the mean difference, in the units of the data
  g_z              standardised effect for paired designs: mean(d)/sd(d) with
                   Hedges' small-sample correction J = 1 - 3/(4(n-1)-1).
                   With 4-5 seeds whose variance is small, g_z can be large for
                   differences that are small in absolute terms: read it next to
                   the raw difference, never alone.
  PS               probability of superiority for dependent samples (Grissom & Kim):
                   the share of repetitions whose own difference is positive, ties
                   counted one half. 0.5 = no effect, 1 or 0 = every repetition on one
                   side. It is the paired counterpart of the Vargha-Delaney A12 and is
                   read with the same thresholds (|PS-0.5| < 0.06 negligible, < 0.14
                   small, < 0.21 medium, larger = large). Descriptive only: the
                   repetitions are not independent, so inference stays at seed level.
                   For RQ1, which has no repetitions, it is computed over the seeds.
  seeds            number of seeds whose own difference has the sign of the mean:
                   the distribution-free summary of consistency at this n.
  p_adj            Benjamini-Hochberg adjusted p within the test's family (false
                   discovery rate), the correction used in the paper. A family is one
                   question asked over several settings (one table, or one paragraph
                   reporting a set of tests); the aim within it is to say in which
                   settings an effect is present, which is what FDR control is for.
                   BH remains valid under the positive dependence induced by shared
                   seeds (Benjamini & Yekutieli 2001, PRDS).
  p_holm           Holm-Bonferroni adjusted p within the family (family-wise error),
                   reported for readers who prefer the more conservative control.

Inputs : argv[1] = package root;  argv[2] = output folder
Outputs: stats_all.csv (one row per test), tab_stats_all.tex (supplementary table)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
DS_ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]

rows = []


def ps(rep_diffs):
    r = np.asarray(rep_diffs, float)
    return float(((r > 0).sum() + 0.5 * (r == 0).sum()) / len(r))


def magnitude(p):
    a = abs(p - 0.5)
    return "negligible" if a < 0.06 else "small" if a < 0.14 else "medium" if a < 0.21 else "large"


def test(family, setting, values, rep_diffs=None, note=""):
    v = np.asarray(values, float)
    n = len(v)
    m, sd = v.mean(), v.std(ddof=1)
    t, p = stats.ttest_1samp(v, 0.0)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    J = 1 - 3 / (4 * (n - 1) - 1)
    rows.append(dict(family=family, setting=setting, n=n, mean=m, ci_low=m - half, ci_high=m + half,
                     g_z=(m / sd * J) if sd > 0 else np.nan, t=t, p=p,
                     seeds=int((np.sign(v) == np.sign(m)).sum()),
                     PS=ps(v if rep_diffs is None else rep_diffs), note=note))


# ------------------------------------------------------------------ RQ1
# test accuracy (test_set.csv) minus federated-evaluation accuracy (round-5 weights), per seed
det = pd.read_csv(f"{ROOT}/rq2_multiseed_stats/results/rq2_seed_detail.csv")
fed = pd.read_csv(f"{ROOT}/experiments/analisi/fed_eval_metrics.csv")
fed = fed[fed.metric == "accuracy"]
for ds in DS_ORDER:
    diffs = []
    for _, r in det[det.dataset == ds].drop_duplicates("seed").iterrows():
        seed_dir = os.path.dirname(os.path.dirname(os.path.join(ROOT, r.source_dir)))
        t = pd.read_csv(os.path.join(seed_dir, "test_set.csv"))
        f = fed[(fed.dataset == ds) & (fed.seed == r.seed)]
        assert len(f) == 1, f"{ds}/{r.seed}: fed-eval row missing"
        diffs.append((t.actual == t.predicted).mean() - f.value.iloc[0])
    test("RQ1 test acc - fed. eval acc", ds, diffs)

# ------------------------------------------------------------------ RQ2
for (ds, pf), g in det.groupby(["dataset", "profile"]):
    reps = np.concatenate([(lambda x: x.ED_1.values - x.ED_2.values)(pd.read_csv(os.path.join(ROOT, sd)))
                           for sd in g.source_dir])
    test("RQ2 ED1 - ED2", f"{ds}/{pf}", (g.mean_ED1 - g.mean_ED2).values, reps)

# ------------------------------------------------------------------ RQ4
d = pd.read_csv(f"{ROOT}/finetune_operational/results/finetune_results_N3_v3.csv")
assert len(d) == 6480
for c in ["s1", "s2", "s3", "s3_refreshed"]:
    d["mse_" + c] = d["err_" + c] ** 2
PROF = ["random", "unbalanced_v1", "unbalanced_v2"]


def per_seed(g, col):
    return g.groupby("seed")[col].mean()


for ds in DS_ORDER:
    for pf in PROF:
        g = d[(d.dataset == ds) & (d.profile == pf)]
        a2 = g[g.arm == "A2"]
        test("RQ4 gain, operational (Table 5)", f"{ds}/{pf}", per_seed(a2, "true_acc_diff").values,
             a2.true_acc_diff.values)
        test("RQ4 gain, test set (Table 5)", f"{ds}/{pf}", per_seed(a2, "test_acc_diff").values,
             a2.test_acc_diff.values)
        for col, fam in [("true_acc_diff", "RQ4 A1 - A2, operational (Table 6)"),
                         ("test_acc_diff", "RQ4 A1 - A2, test set (Table 6)")]:
            s = g[g.arm.isin(["A1", "A2"])].groupby(["seed", "arm"])[col].mean().unstack()
            w = g[g.arm.isin(["A1", "A2"])].pivot_table(index=["seed", "rep"], columns="arm", values=col)
            test(fam, f"{ds}/{pf}", (s.A1 - s.A2).values, (w.A1 - w.A2).values)
        # refresh: MSE of S3-r minus MSE of S3 on the adapted model (negative = refresh helps)
        test("RQ4 S3-r - S3, MSE after adaptation", f"{ds}/{pf}",
             (per_seed(a2, "mse_s3_refreshed") - per_seed(a2, "mse_s3")).values,
             (a2.mse_s3_refreshed - a2.mse_s3).values)
    g = d[d.dataset == ds]
    a0, a2 = g[g.arm == "A0"], g[g.arm == "A2"]
    key = ["seed", "profile", "rep"]
    pair = a2.set_index(key).join(a0.set_index(key), lsuffix="_a2", rsuffix="_a0", how="inner")
    assert len(pair) == len(a2) == len(a0), f"{ds}: A0 and A2 do not pair by (seed, profile, rep)"
    for c in ["s1", "s2"]:
        test("RQ4 S1/S2 MSE after - before", f"{ds}/{c.upper()}",
             (per_seed(a2, "mse_" + c) - per_seed(a0, "mse_" + c)).values,
             (pair["mse_" + c + "_a2"] - pair["mse_" + c + "_a0"]).values)
    test("RQ4 S3 bias before adaptation", ds, per_seed(a0, "err_s3").values, a0.err_s3.values)
    test("RQ4 S3 MSE after - before", ds, (per_seed(a2, "mse_s3") - per_seed(a0, "mse_s3")).values,
         (pair.mse_s3_a2 - pair.mse_s3_a0).values)
    a2s = a2.assign(stale=a2.err_s3 - a2.err_s3_refreshed)
    test("RQ4 S3 stale term", ds, per_seed(a2s, "stale").values, a2s.stale.values)

# family-level consistency of the local gain (claim: "improves every node in every setting")
_g = d[d.arm == "A2"].groupby(["dataset", "profile", "seed"]).true_acc_diff.mean()
FAMILY_SIGN = dict(positive=int((_g > 0).sum()), total=len(_g),
                   p=stats.binomtest(int((_g > 0).sum()), len(_g)).pvalue)

df = pd.DataFrame(rows)
# order rows as in the paper: dataset order, then uniform, random, v1, v2
_PORD = {"uniform": 0, "random": 1}
def _key(setting):
    parts = setting.split("/")
    k1 = DS_ORDER.index(parts[0]) if parts[0] in DS_ORDER else 9
    p = parts[1] if len(parts) > 1 else ""
    k2 = _PORD.get(p, 2 if p in ("unbalanced_v1", "S1") else 3 if p in ("unbalanced_v2", "S2") else 2)
    if p.startswith("unbalanced") and p not in ("unbalanced_v1", "unbalanced_v2"):
        k2 = 2 + sorted([x for x in det[det.dataset == parts[0]].profile.unique()
                         if x.startswith("unbalanced")]).index(p)
    return (k1, k2)
df["_fam"] = pd.Categorical(df.family, categories=list(dict.fromkeys(df.family)), ordered=True)
df["_k"] = df.setting.map(_key)
df = df.sort_values(["_fam", "_k"]).drop(columns=["_fam", "_k"]).reset_index(drop=True)
df["magnitude"] = df.PS.map(magnitude)

# Holm within family
df["p_holm"] = np.nan
for fam, g in df.groupby("family"):
    order = g.p.sort_values().index
    m = len(g)
    adj, running = [], 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (m - k) * g.loc[idx, "p"]))
        adj.append((idx, running))
    for idx, v in adj:
        df.loc[idx, "p_holm"] = v
# Benjamini-Hochberg within family
df["p_adj"] = np.nan
for fam, g in df.groupby("family"):
    p = g.p.values
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for k in range(m - 1, -1, -1):
        prev = min(prev, p[o[k]] * m / (k + 1))
        adj[o[k]] = prev
    df.loc[g.index, "p_adj"] = adj
df["sig"] = df.p < ALPHA
df["sig_adj"] = df.p_adj < ALPHA
df["sig_holm"] = df.p_holm < ALPHA
df.to_csv(f"{OUT}/stats_all.csv", index=False)

# ------------------------------------------------------------------ summary
print(f"tests: {len(df)} in {df.family.nunique()} families")
summ = df.groupby("family", sort=False).agg(tests=("p", "size"), raw=("sig", "sum"), bh=("sig_adj", "sum"),
                                            holm=("sig_holm", "sum"))
print(summ.to_string())
lost = df[df.sig & ~df.sig_adj]
print(f"\nsignificant at alpha = 0.05 but not after BH: {len(lost)}")
for r in lost.itertuples():
    print(f"  {r.family:42s} {r.setting:36s} p={r.p:.4f} p_adj={r.p_adj:.4f} seeds {r.seeds}/{r.n} "
          f"mean={r.mean:+.4f} PS={r.PS:.2f} ({r.magnitude})")


# ------------------------------------------------------------------ LaTeX (supplementary)
def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


V_LABEL = {"unbalanced_0to4": "v1", "unbalanced_5to9": "v2", "unbalanced_0": "v1", "unbalanced_1": "v2",
           "unbalanced_0to1": "v1", "unbalanced_1to2": "v2", "unbalanced_0to3": "v1", "unbalanced_3to6": "v2",
           "unbalanced_v1": "v1", "unbalanced_v2": "v2"}
DS_SHORT = {"CIFAR10": "CIFAR10", "FMNIST": "FMNIST", "Sentiment140": "Sent.140",
            "FinancialSentiment": "Fin.Sent.", "Covertype": "Covertype"}


def short(setting):
    parts = setting.split("/")
    parts[0] = DS_SHORT.get(parts[0], parts[0])
    if len(parts) > 1:
        parts[1] = V_LABEL.get(parts[1], parts[1])
    return " / ".join(parts)


L = [r"{\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{longtable}{lrcrrrrr}",
     r"\caption{All statistical tests of the study.}\label{tab:allstats}\\",
     r"\textbf{Setting} & \textbf{diff.} & \textbf{95\% CI} & \textbf{PS} & \textbf{seeds} & "
     r"$p$ & $p_{adj}$ & $p_H$ \\",
     r"\midrule\endhead"]
for fam, g in df.groupby("family", sort=False):
    L.append(r"\multicolumn{8}{l}{\textit{" + fam.replace("&", r"\&") + r"}} \\")
    for r in g.itertuples():
        st = short(r.setting)
        L.append(f"{st} & {r.mean:+.4f} & [{r.ci_low:+.4f}, {r.ci_high:+.4f}] & {r.PS:.2f} & "
                 f"{r.seeds}/{r.n} & {pf(r.p)} & {pf(r.p_adj)} & {pf(r.p_holm)} \\\\")
L.append(r"\end{longtable}}")
open(f"{OUT}/tab_stats_all.tex", "w").write("\n".join(L) + "\n")
print(f"\nlocal gain positive in {FAMILY_SIGN['positive']}/{FAMILY_SIGN['total']} seed-profile pairs, "
      f"sign test p = {FAMILY_SIGN['p']:.1e}")
print(f"\nwritten {OUT}/stats_all.csv and {OUT}/tab_stats_all.tex")
