#!/usr/bin/env python3
"""
Figura e numeri di RQ5: distanza fra il profilo del nodo e la distribuzione della
popolazione, contro l'effetto locale e globale dell'adattamento (campagna v3).

La distribuzione di classe del pool operazionale viene da
finetune_operational/results/analysis/class_distributions.csv (riga
`split == "operational_pool"`), calcolata direttamente dal codice che
costruisce il pool (load_data_test di ciascun task.py), non stimata da un
campione.

In precedenza era stimata indirettamente dal braccio A_natural_pool_random
della campagna v2 archiviata (v3 non ha un braccio che campioni
uniformemente dal pool grezzo). La sostituzione CAMBIA i numeri riportati
nel testo (Pearson/Spearman aggregati di RQ5), non per rumore campionario
ma per un difetto di disegno della vecchia stima: A_natural_pool_random
campiona da `remaining_pool = pool \\ eval_idx`, ed EVAL e' estratto secondo
il profilo VERO del nodo — rimuovere 150 esempi pesati su un profilo sposta
il resto del pool nella direzione opposta, in modo comune ai tre nodi (non
differenziale per profilo, quindi invisibile a un controllo "varia per
profilo?"). Con 450 righe da 50 esempi (22.500 estrazioni) l'errore
standard atteso su Financial Sentiment (classe dominante ~0.82) e' 0.0026;
lo scarto osservato fra le due stime e' 0.0174, oltre sei errori standard —
non e' rumore. Materiale solo su Financial Sentiment (pool di 6.731
esempi, il piu' piccolo e il piu' sbilanciato dei cinque): gli altri quattro
hanno pool da 9.000 a 599.000 esempi, che 150 non spostano in modo
rilevabile.

Il profilo del nodo (l'altro estremo di ogni distanza, sull'asse x) e' il
vettore fisso di finetune_operational/dataset_specs.py, selezionato per
dataset e per profilo. In precedenza era la media di label_class_dist sui 50
esempi: quella colonna e' la distribuzione delle etichette VERE dei 50
esempi scelti per il fine-tuning (somma a 50, non al profilo del nodo), un
campione rumoroso del profilo, non il profilo stesso, che e' invece fisso e
noto per costruzione.

Uso: python3 make_fig_rq5.py v3.csv class_distributions.csv [dir_figure]
"""
import sys, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "finetune_operational"))
from dataset_specs import DATASETS_BY_NAME

V3, CLASS_DIST = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "figs"
ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]
LAB = {"CIFAR10": "CIFAR10", "FMNIST": "FMNIST", "Sentiment140": "Sent. 140",
       "FinancialSentiment": "Fin. Sent.", "Covertype": "Covertype"}
MARK = {"random": "o", "unbalanced_v1": "s", "unbalanced_v2": "^"}
COL = dict(zip(ORDER, plt.cm.tab10.colors))

v3 = pd.read_csv(V3)
class_dist = pd.read_csv(CLASS_DIST)
assert len(v3) == 6480 and sorted(v3.arm.unique()) == ["A0", "A1", "A2"]


def vec(s, K):
    v = np.zeros(K)
    for k, p in json.loads(s).items():
        v[int(k)] = float(p)
    return v / v.sum()


def true_profile_vec(ds, profile, K):
    """Profilo VERO e fisso del nodo, da dataset_specs.py (non stimato da un campione)."""
    v = np.zeros(K)
    for k, p in DATASETS_BY_NAME[ds].profiles[profile].items():
        v[int(k)] = float(p)
    assert abs(v.sum() - 1.0) < 1e-9, f"{ds}/{profile}: il profilo in dataset_specs.py somma a {v.sum()}"
    return v


def population_from_class_distributions(dataset, K):
    row = class_dist[(class_dist.dataset == dataset) & (class_dist.split == "operational_pool")]
    assert len(row) == 1, f"{dataset}: attesa 1 riga operational_pool in {CLASS_DIST}, trovate {len(row)}"
    row = row.iloc[0]

    # il numero di classi con un valore non nullo deve coincidere con K (quello
    # dedotto da label_class_dist della campagna v3): ne' in meno (dataset
    # sbagliato) ne' in piu' (colonne di riempimento di un altro dataset con
    # piu' classi lette per errore).
    present = [k for k in range(10) if pd.notna(row.get(f"class_{k}"))]
    assert present == list(range(K)), (
        f"{dataset}: {len(present)} classi non nulle in {CLASS_DIST} (attese {K}, "
        f"indici {present})"
    )

    v = np.array([row[f"class_{k}"] for k in range(K)], dtype=float)
    # class_distributions.csv memorizza 4 decimali: ogni classe porta al piu'
    # 5e-5 di arrotondamento, la somma al piu' K*5e-5. Tolleranza derivata
    # dalla precisione del file, non allargata a occhio (una soglia piu'
    # larga non distinguerebbe un arrotondamento da una distribuzione
    # sbagliata) — stesso bound di make_tab_rq5_selection.py.
    assert abs(v.sum() - 1.0) <= K * 5e-5, \
        f"{dataset}: le probabilita' sommano a {v.sum():.6f}, oltre l'arrotondamento a 4 decimali"
    return v / v.sum()


# N1-stile: verifica una volta sola, per tutti e 5 i dataset, che la riga
# operational_pool esista in class_distributions.csv prima di usarla ovunque.
for _ds in ORDER:
    _rows = class_dist[(class_dist.dataset == _ds) & (class_dist.split == "operational_pool")]
    assert len(_rows) == 1, f"{_ds}: riga operational_pool assente o duplicata in {CLASS_DIST}"


rows = []
for ds in ORDER:
    g3 = v3[(v3.dataset == ds) & (v3.arm == "A2")]
    K = max(int(k) for s in g3.label_class_dist.dropna() for k in json.loads(s)) + 1
    pool = population_from_class_distributions(ds, K)
    for pf, h in g3.groupby("profile"):
        prof = true_profile_vec(ds, pf, K)
        rows.append(dict(dataset=ds, profile=pf,
                         dist=float(np.linalg.norm(prof - pool)),
                         local=float(h.groupby("seed").true_acc_diff.mean().mean()),
                         glob=float(h.groupby("seed").test_acc_diff.mean().mean())))
t = pd.DataFrame(rows)
assert len(t) == 15 and (t.local > 0).all()
# Path corretto: prima era f"{OUT}/../rq5_distance_vs_effect_v3.csv", che con
# OUT="figs" (il default, per il PDF) finiva alla radice della repo. Va invece
# nella stessa cartella di rq5_node_selection_nodes.csv/rq5_node_selection_rules.csv
# (make_tab_rq5_selection.py) — calcolato dalla posizione dello script, non da
# OUT, cosi' non dipende da come lo script e' invocato.
TABLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")
os.makedirs(TABLES_DIR, exist_ok=True)
t.to_csv(os.path.join(TABLES_DIR, "rq5_distance_vs_effect_v3.csv"), index=False)

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True)
h1 = [plt.Line2D([], [], marker="o", ls="", color=COL[k], label=LAB[k], ms=5) for k in ORDER]
for ax, col, ylab in [(axes[0], "local", "local gain (p.p.)"),
                      (axes[1], "glob", "change on centralized test set (p.p.)")]:
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    for ds in ORDER:
        g = t[t.dataset == ds].sort_values("dist")
        ax.plot(g.dist, g[col] * 100, "-", color=COL[ds], lw=1.0, alpha=0.75, zorder=2)
        for _, r in g.iterrows():
            ax.scatter(r["dist"], r[col] * 100, s=30, color=COL[ds],
                       marker=MARK[r["profile"]], edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_xlabel("distance between node profile and population")
    ax.set_ylabel(ylab)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(handles=h1, loc="upper left", frameon=False, handletextpad=0.4,
               borderpad=0.2, labelspacing=0.25)
fig.tight_layout()
fig.savefig(f"{OUT}/rq5_distance_effect.pdf", bbox_inches="tight")

x = t.groupby("dataset").dist.transform(lambda s: s - s.mean())
yg = t.groupby("dataset").glob.transform(lambda s: s - s.mean())
yl = t.groupby("dataset").local.transform(lambda s: s - s.mean())
print(f"scritta {OUT}/rq5_distance_effect.pdf")
print(f"  vs effetto globale : Pearson {pearsonr(x, yg)[0]:+.3f}  Spearman {spearmanr(x, yg)[0]:+.3f}")
print(f"  vs effetto locale  : Pearson {pearsonr(x, yl)[0]:+.3f}  Spearman {spearmanr(x, yl)[0]:+.3f}")
for ds in ORDER:
    g = t[t.dataset == ds]
    print(f"    {ds:20s} Spearman entro dataset (globale) {spearmanr(g.dist, g.glob)[0]:+.2f}"
          f"   escursione globale {(g.glob.max()-g.glob.min())*100:.2f} p.p.")
