#!/usr/bin/env python3
"""
Genera le quattro tabelle LaTeX di RQ4 dalla campagna v3, senza valori trascritti.

  tab:rq4gain        effetto dell'adattamento rispetto al modello globale
  tab:rq4select      confronto fra i due criteri di selezione delle etichette
  tab:rq4strategies  errore delle tre strategie di stima, prima e dopo l'adattamento
  tab:rq4s3          decomposizione dello spostamento della Strategia 3

Uso: python3 make_tab_rq4.py finetune_results_N3_v3.csv [dir_output] [stats_all.csv]

Tab. V e VI riportano, per ogni test, la probabilita' di superiorita' (PS) e il p
corretto con Benjamini-Hochberg nella famiglia, letti da stats_all.csv (prodotto
da stats_all.py); il p grezzo calcolato qui deve coincidere con quello del file.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

CSV = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
STATS = sys.argv[3] if len(sys.argv) > 3 else f"{OUT}/stats_all.csv"
_st = pd.read_csv(STATS).set_index(["family", "setting"])


def adj(r, family, setting):
    """Aggiunge PS e p corretto (BH) a un risultato, verificando che il p grezzo coincida."""
    x = _st.loc[(family, setting)]
    assert abs(x.p - r["p"]) < 1e-12, f"{family}/{setting}: p {r['p']} != stats_all {x.p}"
    return dict(r, padj=float(x.p_adj), ps=float(x.PS))

ORDER = [("CIFAR10", "CIFAR10"), ("FMNIST", "FMNIST"), ("Sentiment140", "Sent. 140"),
         ("FinancialSentiment", "Fin. Sent."), ("Covertype", "Covertype")]
PROF = [("random", "random"), ("unbalanced_v1", "unb.~v1"),
        ("unbalanced_v2", "unb.~v2")]

d = pd.read_csv(CSV)

# ---------------------------------------------------------------- assert
assert len(d) == 6480, f"attese 6480 righe, trovate {len(d)}"
assert sorted(d.arm.unique()) == ["A0", "A1", "A2"], d.arm.unique()
assert (d[d.arm == "A0"].true_acc_diff == 0).all(), "A0 non e' un no-op in locale"
assert (d[d.arm == "A0"].test_acc_diff == 0).all(), "A0 non e' un no-op sul test"
assert ((d.n_eval == 200) & (d.n_w == 200)).all(), "EVAL/W non sono da 200"
assert (d[d.arm != "A0"].n_label == 50).all() and (d[d.arm == "A0"].n_label == 0).all()
# le stime devono avere il bersaglio giusto
for s in ["s1", "s2", "s3", "s3_refreshed"]:
    assert np.allclose(d["err_" + s], d["est_" + s] - d.true_acc_after), f"err_{s} incoerente"
# su A0 il modello non cambia, quindi il ricalcolo per classe non puo' cambiare nulla
a0 = d[d.arm == "A0"]
assert np.array_equal(a0.est_s3.values, a0.est_s3_refreshed.values), \
    "est_s3 != est_s3_refreshed su A0: il ricalcolo non e' quello che crediamo"
for c in ["s1", "s2", "s3", "s3_refreshed"]:
    d["mse_" + c] = d["err_" + c] ** 2


def vs_zero(g, col):
    """Test a livello di seed: media delle medie per seed, contro zero."""
    s = g.groupby("seed")[col].mean().values
    n = len(s)
    return dict(m=s.mean(), p=ttest_1samp(s, 0).pvalue, n=n,
                ag=int((np.sign(s) == np.sign(s.mean())).sum()))


def paired(g, a, b, col):
    """Differenza appaiata fra due condizioni, sulle medie per seed."""
    s = g[g.arm.isin([a, b])].groupby(["seed", "arm"])[col].mean().unstack()
    v = (s[a] - s[b]).values
    n = len(v)
    return dict(m=v.mean(), p=ttest_1samp(v, 0).pvalue, n=n,
                ag=int((np.sign(v) == np.sign(v.mean())).sum()))


def bold(r, dec=4):
    s = f"{r['m']:+.{dec}f}"
    return f"\\textbf{{{s}}}" if r.get("padj", r["p"]) < 0.05 else s


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def head(caption, label, cols, hdr, star=True):
    env = "table*" if star else "table"
    return [f"\\begin{{{env}}}[t]", r"\centering", f"\\caption{{{caption}}}",
            f"\\label{{{label}}}", r"\footnotesize\setlength{\tabcolsep}{3pt}",
            f"\\begin{{tabular}}{{{cols}}}", hdr, r"\midrule"], env


# ============================================ 1. effetto dell'adattamento
L, env = head(
    r"RQ4. Effect of local fine-tuning on operational and test accuracy.",
    "tab:rq4gain", "l|l|cccc|cccc",
    r"\textbf{Dataset} & \textbf{Profile} & \textbf{$\Delta OAcc$} & \textbf{PS} & \textbf{$p_{adj}$} & "
    r"\textbf{seeds} & \textbf{$\Delta Acc_{test}$} & \textbf{PS} & \textbf{$p_{adj}$} & \textbf{seeds} \\")
n_pos = n_sig = n_unan = n_glob_neg = 0
for ds, lab in ORDER:
    if ds != ORDER[0][0]:
        L.append(r"\midrule")
    for i, (pf, plab) in enumerate(PROF):
        g = d[(d.dataset == ds) & (d.profile == pf) & (d.arm == "A2")]
        lo = adj(vs_zero(g, "true_acc_diff"), "RQ4 gain, operational (Table 5)", f"{ds}/{pf}")
        gl = adj(vs_zero(g, "test_acc_diff"), "RQ4 gain, test set (Table 5)", f"{ds}/{pf}")
        n_pos += lo["m"] > 0
        n_sig += lo["m"] > 0 and lo["padj"] < 0.05
        n_unan += lo["ag"] == lo["n"]
        n_glob_neg += gl["m"] < 0 and gl["padj"] < 0.05
        L.append(f"{lab if i == 0 else ''} & {plab} & {bold(lo)} & {lo['ps']:.2f} & {pfmt(lo['padj'])} & "
                 f"{lo['ag']}/{lo['n']} & {bold(gl)} & {gl['ps']:.2f} & {pfmt(gl['padj'])} & "
                 f"{gl['ag']}/{gl['n']} \\\\")
L += [r"\end{tabular}", f"\\end{{{env}}}"]
open(f"{OUT}/tab_rq4_gain.tex", "w").write("\n".join(L) + "\n")

# ============================================ 2. criterio di selezione
L, env = head(
    r"RQ4. Profile-based (A1) against random (A2) selection of the inputs to label.",
    "tab:rq4select", "l|l|cccc|cccc",
    r"\textbf{Dataset} & \textbf{Profile} & "
    r"\multicolumn{4}{c|}{\textbf{A1 $-$ A2, operational}} & "
    r"\multicolumn{4}{c}{\textbf{A1 $-$ A2, test set}} \\" "\n"
    r" & & \textbf{diff.} & \textbf{PS} & \textbf{$p_{adj}$} & \textbf{seeds} & "
    r"\textbf{diff.} & \textbf{PS} & \textbf{$p_{adj}$} & \textbf{seeds} \\")
n_sel_sig = 0
for ds, lab in ORDER:
    if ds != ORDER[0][0]:
        L.append(r"\midrule")
    for i, (pf, plab) in enumerate(PROF):
        g = d[(d.dataset == ds) & (d.profile == pf)]
        a = adj(paired(g, "A1", "A2", "true_acc_diff"), "RQ4 A1 - A2, operational (Table 6)", f"{ds}/{pf}")
        b = adj(paired(g, "A1", "A2", "test_acc_diff"), "RQ4 A1 - A2, test set (Table 6)", f"{ds}/{pf}")
        n_sel_sig += a["padj"] < 0.05
        L.append(f"{lab if i == 0 else ''} & {plab} & {bold(a)} & {a['ps']:.2f} & {pfmt(a['padj'])} & "
                 f"{a['ag']}/{a['n']} & {bold(b)} & {b['ps']:.2f} & {pfmt(b['padj'])} & "
                 f"{b['ag']}/{b['n']} \\\\")
L += [r"\end{tabular}", f"\\end{{{env}}}"]
open(f"{OUT}/tab_rq4_selection.tex", "w").write("\n".join(L) + "\n")

# ============================================ 3. strategie di stima
L, env = head(
    r"RQ4. MSE of the estimation strategies before (A0) and after (A2) adaptation.",
    "tab:rq4strategies", "l|ccc|cccc",
    r"\textbf{Dataset} & \multicolumn{3}{c|}{\textbf{before adaptation (A0)}} & "
    r"\multicolumn{4}{c}{\textbf{after adaptation (A2)}} \\" "\n"
    r" & \textbf{S1} & \textbf{S2} & \textbf{S3} & \textbf{S1} & \textbf{S2} & "
    r"\textbf{S3} & \textbf{S3-r} \\")


def mse(g, c):
    return g.groupby("seed")["mse_" + c].mean().mean()


def e(x):
    m, ex = f"{x:.2e}".split("e")
    return f"${m}\\cdot 10^{{{int(ex)}}}$"


for ds, lab in ORDER:
    g0 = d[(d.dataset == ds) & (d.arm == "A0")]
    g2 = d[(d.dataset == ds) & (d.arm == "A2")]
    L.append(f"{lab} & {e(mse(g0,'s1'))} & {e(mse(g0,'s2'))} & {e(mse(g0,'s3'))} & "
             f"{e(mse(g2,'s1'))} & {e(mse(g2,'s2'))} & {e(mse(g2,'s3'))} & "
             f"{e(mse(g2,'s3_refreshed'))} \\\\")
L += [r"\end{tabular}", f"\\end{{{env}}}"]
open(f"{OUT}/tab_rq4_strategies.tex", "w").write("\n".join(L) + "\n")

# ============================================ 4. decomposizione Strategia 3
L, env = head(
    r"RQ4. Decomposition of the error of Strategy 3 after adaptation.",
    "tab:rq4s3", "l|c|cc|c|c|c",
    r"\textbf{Dataset} & \textbf{bias (A0)} & \textbf{stale} & \textbf{other} & "
    r"\textbf{bias (A2)} & \textbf{$|$bias$|$ grows} & \textbf{MSE ratio} \\", star=False)
rows = []
for ds, lab in ORDER:
    g = d[d.dataset == ds]
    a0, a2 = g[g.arm == "A0"], g[g.arm == "A2"]
    b0 = a0.groupby("seed").err_s3.mean().mean()
    b2 = a2.groupby("seed").err_s3.mean().mean()
    stale = a2.groupby("seed").apply(lambda x: (x.err_s3 - x.err_s3_refreshed).mean(),
                                     include_groups=False).mean()
    other = a2.groupby("seed").err_s3_refreshed.mean().mean() - b0
    ratio = mse(a2, "s3") / mse(a0, "s3")
    assert abs(b0 + stale + other - b2) < 1e-9, f"{ds}: la decomposizione non chiude"
    rows.append((ds, b0, stale, other, b2, ratio))
    L.append(f"{lab} & {b0:+.4f} & {stale:+.4f} & {other:+.4f} & {b2:+.4f} & "
             f"{'yes' if abs(b2) > abs(b0) else 'no'} & {ratio:.2f} \\\\")
L += [r"\end{tabular}", f"\\end{{{env}}}"]
open(f"{OUT}/tab_rq4_s3.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- riepilogo
assert all(st < 0 for _, _, st, _, _, _ in rows), \
    "l'effetto stale non e' negativo ovunque: la narrativa del testo non regge"
print("scritte tab_rq4_gain.tex, tab_rq4_selection.tex, tab_rq4_strategies.tex, tab_rq4_s3.tex")
print(f"  guadagno locale positivo            : {n_pos}/15")
print(f"  positivo e significativo (BH)       : {n_sig}/15")
print(f"  con i seed unanimi                  : {n_unan}/15")
print(f"  effetto globale negativo e sig. (BH): {n_glob_neg}/15")
print(f"  A1 vs A2 significative              : {n_sel_sig}/15")
print(f"  effetto stale negativo              : {sum(1 for r in rows if r[2] < 0)}/5")
print(f"  MSE di S3 peggiora                  : {sum(1 for r in rows if r[5] > 1)}/5")
