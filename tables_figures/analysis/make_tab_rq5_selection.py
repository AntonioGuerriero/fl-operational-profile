#!/usr/bin/env python3
"""
RQ5. Selezione dei nodi da adattare, valutata sulle federazioni gia' misurate.

Domanda: un server che puo' adattare solo k dei K nodi fa meglio a sceglierli con
un criterio calcolabile senza etichette, o a caso?

Criterio: distanza euclidea fra il profilo del nodo STIMATO con il Metodo I e la
distribuzione di classe della popolazione. E' l'unica quantita' della famiglia che
un server possiede davvero: le etichette predette gli arrivano, quelle vere no.
Come riferimento superiore calcoliamo lo stesso criterio sul profilo VERO del nodo
(il vettore fisso di finetune_operational/dataset_specs.py, selezionato per dataset
e per profilo), per misurare quanto costa la distorsione del Metodo I documentata
in RQ2.

In precedenza crit_true usava la media di label_class_dist sui 50 esempi: quella
colonna e' la distribuzione delle etichette VERE dei 50 esempi scelti per il
fine-tuning (somma a 50, non al profilo del nodo), un campione rumoroso del
profilo, non il profilo stesso. Il profilo del nodo e' invece fisso e noto per
costruzione, quindi va letto da dataset_specs.py, non stimato da un campione.

Riferimento casuale: la media su TUTTI i sottoinsiemi di cardinalita' k coincide
con la media su tutti i K nodi, per qualunque k. Il confronto e' quindi esatto e
non stimato per simulazione.

UNITA' DI ANALISI. I tre nodi di una federazione portano tre profili FISSI, uguali
in tutti i seed, quindi la regola sceglie lo stesso profilo in ogni seed dello
stesso dataset: le 24 federazioni non sono 24 decisioni indipendenti ma 5. Con
cinque unita' non riportiamo test di significativita', ma la media per dataset e il
conteggio dei segni.

STABILITA' RISPETTO ALLA STIMA DEL POOL. La scelta della regola dipende dalla
distribuzione di popolazione, che e' essa stessa una stima. Per la disuguaglianza
triangolare, sostituire il pool p con p' sposta ogni criterio di al massimo
||p - p'||, quindi riduce il divario fra due nodi di al massimo 2||p - p'||: se il
divario supera 2||p - p'|| la scelta non puo' cambiare, e con essa non cambia
nessuno dei numeri riportati, che dipendono solo dai dati v3 una volta fissata la
scelta. Lo script stampa per ogni dataset la tolleranza divario/2.

Uso: python3 make_tab_rq5_selection.py v3.csv pool.csv [dir_output] [delta]
  pool.csv: class_distributions.csv, riga split == "operational_pool"
  delta: errore massimo ipotizzato sulla distribuzione di popolazione, in norma
    euclidea. Il valore di default 0.0214 e' il massimo scarto misurato fra due
    stime indipendenti dello stesso pool operazionale (conteggio esatto su tutto il
    pool contro media di campioni uniformi da 50 esempi della campagna v2): 0.0214
    su Financial Sentiment, al piu' 0.0072 sugli altri quattro dataset. Applicarlo
    a tutti i dataset e' conservativo.
"""
import sys, json, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "finetune_operational"))
from dataset_specs import DATASETS_BY_NAME

V3 = sys.argv[1]
POOL = sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
DELTA = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0214
ORDER = ["CIFAR10", "FMNIST", "Sentiment140", "FinancialSentiment", "Covertype"]
LAB = dict(zip(ORDER, ["CIFAR10", "FMNIST", "Sent. 140", "Fin. Sent.", "Covertype"]))
PLAB = {"random": "random", "unbalanced_v1": "unbal. v1", "unbalanced_v2": "unbal. v2"}

d = pd.read_csv(V3)
assert len(d) == 6480 and sorted(d.arm.unique()) == ["A0", "A1", "A2"]
assert (d.num_clients == 3).all(), "l'analisi presuppone federazioni da 3 nodi"

pool_df = pd.read_csv(POOL)
if "split" in pool_df.columns:
    pool_df = pool_df[pool_df.split == "operational_pool"]


def as_vec(s, K):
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


def pool_vec(ds, K):
    r = pool_df[pool_df.dataset == ds]
    assert len(r) == 1, f"{ds}: {len(r)} righe di popolazione nel file del pool"
    v = np.array([float(r.iloc[0][f"class_{i}"]) for i in range(K)])
    # class_distributions.csv memorizza 4 decimali: ogni classe porta al piu' 5e-5 di
    # arrotondamento e la somma al piu' K*5e-5. La tolleranza e' derivata dalla
    # precisione del file, non allargata a occhio: una soglia piu' larga non
    # distinguerebbe un arrotondamento da una distribuzione sbagliata.
    assert abs(v.sum() - 1) <= K * 5e-5, \
        f"{ds}: il pool somma a {v.sum():.6f}, oltre l'arrotondamento a 4 decimali"
    return v / v.sum()


# ------------------------------------------------ un record per (dataset, seed, nodo)
recs = []
for ds in ORDER:
    g = d[(d.dataset == ds) & (d.arm == "A2")]
    K = max(int(k) for s in g.estimated_profile.dropna() for k in json.loads(s)) + 1
    pop = pool_vec(ds, K)
    for (seed, cid), h in g.groupby(["seed", "client_id"]):
        assert len(h) == 30, f"{ds} seed {seed} nodo {cid}: {len(h)} ripetizioni"
        est = np.mean([as_vec(s, K) for s in h.estimated_profile], axis=0)
        tru = true_profile_vec(ds, h.profile.iloc[0], K)
        recs.append(dict(dataset=ds, seed=seed, client=cid, profile=h.profile.iloc[0],
                         crit_est=float(np.linalg.norm(est - pop)),
                         crit_true=float(np.linalg.norm(tru - pop)),
                         local=float(h.true_acc_diff.mean()),
                         glob=float(h.test_acc_diff.mean())))
n = pd.DataFrame(recs)
fed = n.groupby(["dataset", "seed"])
assert (fed.size() == 3).all(), "non tutte le federazioni hanno 3 nodi"
assert fed.ngroups == 24, f"{fed.ngroups} federazioni invece di 24"
print(f"federazioni: {fed.ngroups}   nodi: {len(n)}\n")

RULES = {"near": ("crit_est", False), "far": ("crit_est", True),
         "near (true profile)": ("crit_true", False), "far (true profile)": ("crit_true", True)}


def pick(g, k, by, desc):
    return g.sort_values(by, ascending=not desc).head(k)


def outcome(g, col, k, by, desc):
    """Media su k nodi scelti dalla regola, meno la media su tutti (il caso)."""
    return pick(g, k, by, desc)[col].mean() - g[col].mean()


# ---------------------------------------- le 24 federazioni sono 5 decisioni, non 24
print("Profili distinti scelti sui 5 dataset (5 = una sola decisione per dataset):")
for rname, (by, desc) in RULES.items():
    tot = sum(len({tuple(sorted(pick(g, 1, by, desc).profile)) for (d0, _), g in fed if d0 == ds})
              for ds in ORDER)
    print(f"    {rname:22s} {tot}")

# ---------------------------------------- stabilita' rispetto alla stima del pool
print("\nTolleranza sulla stima del pool: la scelta della regola non puo' cambiare")
print("finche' due stime della popolazione distano meno del valore indicato. Il")
print("divario e' preso sul minimo fra le federazioni, non sulle medie per profilo.")
print(f"    {'dataset':20s}{'near':>10s}{'far':>10s}")
tol = {}
for ds in ORDER:
    gn, gf = [], []
    for (d0, _), g in fed:
        if d0 != ds:
            continue
        v = np.sort(g.crit_est.values)
        gn.append(v[1] - v[0])
        gf.append(v[2] - v[1])
    tol[ds] = dict(near=min(gn) / 2, far=min(gf) / 2)
    print(f"    {LAB[ds]:20s}{tol[ds]['near']:>10.4f}{tol[ds]['far']:>10.4f}")
print(f"    Errore ipotizzato sulla popolazione: delta = {DELTA:.4f} su ogni dataset.")
print("    Una tolleranza sotto delta non invalida il risultato: sposta la scelta in")
print("    quelle federazioni, e il peggior caso e' riportato sotto.")

# peggior caso: in ogni federazione dove il divario e' sotto 2*delta la regola
# potrebbe scegliere il secondo nodo invece del primo
print("\nRegola 'near', k = 1: nominale contro peggior caso a delta fissato.")
print(f"    {'dataset':14s}{'federazioni a rischio':>22s}"
      f"{'locale nom./peggiore':>24s}{'globale nom./peggiore':>24s}")
wc = {}
for ds in ORDER:
    g0 = n[n.dataset == ds]
    out = {}
    for col in ("local", "glob"):
        nom, bad = [], []
        for _, g in g0.groupby("seed"):
            v = g.sort_values("crit_est")
            m = g[col].mean()
            flip = (v.crit_est.iloc[1] - v.crit_est.iloc[0]) < 2 * DELTA
            nom.append(v[col].iloc[0] - m)
            bad.append((v[col].iloc[1] if flip else v[col].iloc[0]) - m)
        out[col] = (float(np.mean(nom)), float(np.mean(bad)))
    risk = sum(int((lambda v: v[1] - v[0])(np.sort(g.crit_est.values)) < 2 * DELTA)
               for _, g in g0.groupby("seed"))
    wc[ds] = out
    print(f"    {LAB[ds]:14s}{risk:>13d}/{g0.seed.nunique():<8d}"
          f"{out['local'][0]*100:>+11.3f}{out['local'][1]*100:>+13.3f}"
          f"{out['glob'][0]*100:>+11.3f}{out['glob'][1]*100:>+13.3f}")
for col, lab in [("local", "guadagno locale"), ("glob", "effetto globale")]:
    v = np.array([wc[ds][col] for ds in ORDER])
    print(f"    media sui 5 dataset, {lab}: nominale {v[:,0].mean()*100:+.3f}"
          f"  peggior caso {v[:,1].mean()*100:+.3f} p.p.")

# la distorsione del Metodo I comprime le distanze sui dataset a popolazione quasi
# uniforme: verifichiamolo invece di affermarlo
for ds in ["CIFAR10", "FMNIST", "Sentiment140"]:
    m = n[n.dataset == ds].groupby("profile")[["crit_est", "crit_true"]].mean()
    assert (m.crit_est < m.crit_true).all(), f"{ds}: la distorsione non comprime"
print("    Verificato: sui tre dataset quasi uniformi tutte e nove le distanze")
print("    stimate sono minori di quelle vere (la distorsione le comprime).")

# ---------------------------------------- risultato, dataset come unita'
rows = []
for k in (1, 2):
    for rname, (by, desc) in RULES.items():
        for col in ("local", "glob"):
            per = {ds: float(np.mean([outcome(g, col, k, by, desc)
                                      for (d0, _), g in fed if d0 == ds])) for ds in ORDER}
            v = np.array(list(per.values()))
            rows.append(dict(k=k, rule=rname, outcome=col, mean=v.mean(),
                             pos=int((v > 0).sum()), neg=int((v < 0).sum()),
                             **{f"ds_{ds}": per[ds] for ds in ORDER}))
res = pd.DataFrame(rows)


def get(k, rule, col):
    return res[(res.k == k) & (res.rule == rule) & (res.outcome == col)].iloc[0]


print("\nVantaggio della selezione rispetto alla scelta casuale, in punti percentuali.")
print("Media sui 5 dataset, ciascuno mediato sui propri seed. Nessun test: cinque")
print("decisioni indipendenti non ne sostengono uno.\n")
for k in (1, 2):
    print(f"  k = {k} su 3 nodi adattati")
    print(f"    {'regola':24s}{'guadagno locale':>17s}{'segni':>9s}{'effetto globale':>18s}{'segni':>9s}")
    for rname in RULES:
        a, b = get(k, rname, "local"), get(k, rname, "glob")
        print(f"    {rname:24s}{a['mean']*100:>+12.3f}{a['pos']:>5d}/5 pos"
              f"{b['mean']*100:>+13.3f}{b['neg']:>5d}/5 neg")
    print()

print("Per dataset, regola 'near' (l'unica stabile su tutti e cinque), k = 1:")
a, b = get(1, "near", "local"), get(1, "near", "glob")
print(f"    {'dataset':14s}{'profilo scelto':>14s}{'guadagno locale':>18s}{'effetto globale':>18s}")
sel = {}
for ds in ORDER:
    p = sorted({pick(g, 1, "crit_est", False).profile.iloc[0]
                for (d0, _), g in fed if d0 == ds})
    sel[ds] = p[0] if len(p) == 1 else "/".join(p)
    print(f"    {LAB[ds]:14s}{sel[ds]:>14s}{a['ds_'+ds]*100:>+18.3f}{b['ds_'+ds]*100:>+18.3f}")

# il testo afferma che per la decisione a k=1 la sostituzione del profilo stimato a
# quello vero non costa nulla: va stampato, non dedotto dall'uguaglianza delle medie
print("\nNodo piu' vicino: criterio stimato contro criterio vero, per federazione.")
for k in (1, 2):
    same = sum(int(set(pick(g, k, "crit_est", False).client) ==
                   set(pick(g, k, "crit_true", False).client)) for _, g in fed)
    print(f"    k = {k}: stessa selezione in {same}/{fed.ngroups} federazioni")

print("\nOrdinamento completo del criterio stimato contro quello vero, per dataset:")
tot_full = 0
for ds in ORDER:
    ok = sum(int(list(g.sort_values("crit_est").client) == list(g.sort_values("crit_true").client))
             for (d0, _), g in fed if d0 == ds)
    tot = sum(1 for (d0, _), _ in fed if d0 == ds)
    tot_full += ok
    print(f"    {LAB[ds]:20s} {ok}/{tot} seed")
print(f"    {'totale':20s} {tot_full}/{fed.ngroups} federazioni")

# ---------------------------------------------------------------- tabella LaTeX
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{RQ5. Adapting the single node whose estimated profile is closest to "
     r"the population, instead of a node chosen at random. Differences in percentage "
     r"points, averaged over the seeds of each dataset. The tolerance is the largest "
     r"error in the estimated population distribution that leaves the choice "
     r"unchanged in every federation of that dataset.}",
     r"\label{tab:rq5select}", r"\small",
     r"\begin{tabular}{lcrrc}", r"\toprule",
     r"Dataset & Node chosen & $\Delta$ local & $\Delta$ global & Tolerance \\",
     r"\midrule"]
for ds in ORDER:
    L.append(f"{LAB[ds]} & {PLAB.get(sel[ds], sel[ds])} & "
             f"{a['ds_'+ds]*100:+.2f} & {b['ds_'+ds]*100:+.2f} & {tol[ds]['near']:.3f} \\\\")
L += [r"\midrule",
      f"Mean & --- & {a['mean']*100:+.2f} & {b['mean']*100:+.2f} & --- \\\\",
      f"Sign & --- & {a['neg']}/5 neg & {b['pos']}/5 pos & --- \\\\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{OUT}/tab_rq5_selection.tex", "w").write("\n".join(L) + "\n")

n.to_csv(f"{OUT}/rq5_node_selection_nodes.csv", index=False)
res.to_csv(f"{OUT}/rq5_node_selection_rules.csv", index=False)
print(f"\nscritti tab_rq5_selection.tex, rq5_node_selection_nodes.csv ({len(n)} nodi),"
      f" rq5_node_selection_rules.csv")
