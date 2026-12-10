#!/usr/bin/env python3
"""
Fig. 4 (new version): a-priori expected distance of Method I against the noise floor
of Method II, both computed before deployment (see make_tab_rq2_apriori.py).

Reading the figure
  x  expected distance of Method I, from the test-set confusion matrix and the profile
  y  expected distance of Method II with 50 labels (noise floor), from the profile alone
  Points above the bisector: Method I is predicted to prevail; below: Method II.
  Marker shape: the method that ACTUALLY prevailed, measured with the true labels.
  A point on the wrong side of the bisector for its shape is a wrong prediction.

Usage: python3 make_fig_rq2_apriori.py <rq2_apriori.csv> <out.pdf>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator

IN_CSV = sys.argv[1] if len(sys.argv) > 1 else "rq2_apriori.csv"
OUT_PDF = sys.argv[2] if len(sys.argv) > 2 else "rq2_apriori_vs_floor.pdf"

LABEL = {"CIFAR10": "CIFAR-10", "FMNIST": "FMNIST", "Sentiment140": "Sent.140",
         "FinancialSentiment": "Fin.Sent.", "Covertype": "Covertype"}
ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]
COLOR = dict(zip(ORDER, plt.get_cmap("tab10").colors))

df = pd.read_csv(IN_CSV)
assert len(df) == 20 and set(df.dataset) == set(ORDER)

fig, ax = plt.subplots(figsize=(3.4, 3.4))
lim = max(df.pred_ED1.max(), df.floor.max()) * 1.05
ax.plot([0, lim], [0, lim], linestyle="--", color="gray", linewidth=1, zorder=1)
ax.text(0.03 * lim, 0.97 * lim, "Method I predicted", fontsize=7, color="gray", va="top")
ax.text(0.97 * lim, 0.03 * lim, "Method II predicted", fontsize=7, color="gray", ha="right")

for ds in ORDER:
    for r in df[df.dataset == ds].itertuples():
        ax.errorbar(r.pred_ED1, r.floor, xerr=1.96 * r.pred_ED1_se, fmt="none",
                    ecolor=COLOR[ds], elinewidth=0.8, zorder=2)
        ax.scatter(r.pred_ED1, r.floor, marker="o" if r.obs == "I" else "s",
                   color=COLOR[ds], edgecolor="black", linewidth=0.6, s=45, zorder=3)
        if r.pred != r.obs:
            ax.annotate(f"{LABEL[ds]} {r.profile.replace('unbalanced_3to6', 'unb. v2')}",
                        (r.pred_ED1, r.floor), xytext=(6, -30), textcoords="offset points",
                        fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))

h1 = [plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLOR[d],
                 markeredgecolor="black", markersize=7, label=LABEL[d]) for d in ORDER]
leg = ax.legend(handles=h1, loc="upper right", frameon=False, fontsize=7)
ax.add_artist(leg)
h2 = [plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
                 markeredgecolor="black", markersize=7, label="Method I observed"),
      plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor="none",
                 markeredgecolor="black", markersize=7, label="Method II observed")]
ax.legend(handles=h2, loc="upper right", bbox_to_anchor=(1.03, 0.56), frameon=False, fontsize=7)

ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_aspect("equal")
ax.xaxis.set_major_locator(MultipleLocator(0.05))
ax.yaxis.set_major_locator(MultipleLocator(0.05))
ax.set_xlabel(r"Expected distance of Method I, $\widehat{ED}_1$")
ax.set_ylabel(r"Noise floor of Method II ($n=50$)")
fig.tight_layout()
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"written {OUT_PDF}")
