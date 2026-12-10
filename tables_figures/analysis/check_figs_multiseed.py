#!/usr/bin/env python3
"""
Verifica che make_figs_multiseed.py riproduca le figure PUBBLICATE (figs/<dataset>/*.pdf).

Per ogni coppia (figura stampata, figura ricostruita) legge la geometria vettoriale dei due PDF
e la converte in unita' di dato con le tacche dell'asse y; confronta:
  boxplot (20)     primo/terzo quartile, mediana, baffi, numero e posizione degli outlier
  barplot (25)     altezza di ogni barra, estremi delle barre d'errore, colore della barra,
                   linee di riferimento (Test Acc / Fed. Eval Acc), limite superiore dell'asse
  tutti            testo identico (etichette, valori stampati nelle legende e nelle annotazioni)
Soglia di accettazione = la risoluzione di lettura, 1 pt del PDF convertito in unita' di dato
(~0.0005 sui boxplot di ED). Lo scarto massimo osservato e' riportato in unita' di dato e in pt.

In aggiunta controlla i dati sottostanti contro experiments/analisi/verifica_figure_multiseed.json
(medie e deviazioni standard fra seed, MSE per strategia, true accuracy dei box, n. punti).

Uso: python3 check_figs_multiseed.py [dir_ricostruite] [dir_pubblicate]
     default: <radice>/figs_generated  <radice>/figs
Esce con 1 se almeno una figura non rientra nella soglia.
"""
import json
import os
import re
import sys

import fitz
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rq2_multiseed_stats"))
from config import DATASETS, EXCLUDED_SEEDS
from compute_rq2_stats import discover_profiles, seed_dir_for

REC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figs_generated")
PUB = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "figs")
FIG_DIR = {"CIFAR10": "cifar_10", "FMNIST": "fmnist", "Sentiment140": "sentiment",
           "FinancialSentiment": "financial_sentiment", "Covertype": "covertype"}
PT_TOL = 1.0   # soglia: 1 pt


def kind(d):
    return d["items"][0][0]


def parse(path, exp=None):
    pg = fitz.open(path)[0]
    dr, words = pg.get_drawings(), pg.get_text("words")
    ax = dr[1]["rect"]                                    # riquadro degli assi
    # tacche dell'asse y: segmenti orizzontali di 3.5 pt che terminano sul bordo sinistro
    tk = sorted((d["rect"].y0 for d in dr if kind(d) == "l" and d["rect"].height < 1e-6
                 and 3 < d["rect"].width < 4 and abs(d["rect"].x1 - ax.x0) < 0.2), reverse=True)
    lab = sorted(((w[1] + w[3]) / 2, w[4]) for w in words
                 if w[2] < ax.x0 - 2 and re.fullmatch(r"-?\d+(\.\d+)?", w[4]))
    lab = [t for _, t in sorted(lab, reverse=True)]
    assert len(tk) == len(lab) >= 2, (path, tk, lab)
    # Esponente dell'etichetta ×10^n (barre MSE). Nel PDF stampato e' una sola parola ("×10−3"); nel
    # ricostruito matplotlib la disegna come mathtext (esponente separato), quindi l'esponente si legge
    # dal PDF stampato e si passa a quello ricostruito. Non e' una differenza di dati.
    if exp is None:
        exp = 0
        for w in words:
            m = re.fullmatch(r"×10([−-]?\d+)", w[4])
            if m:
                exp = int(m.group(1).replace("−", "-"))
    vals = [float(t) * 10.0 ** exp for t in lab]
    a, b = np.polyfit(tk, vals, 1)
    v = lambda y: a * y + b
    # testo confrontato = parole dentro o sotto il riquadro degli assi; l'etichetta dell'esponente
    # sta sopra il riquadro e viene confrontata a parte (presenza di "×10")
    out = dict(texts=sorted(w[4] for w in words if (w[1] + w[3]) / 2 >= ax.y0), exp=exp,
               offset_label=any(w[4].startswith("×10") for w in words),
               per_pt=abs(a), ylim_top=v(ax.y0), page=(pg.rect.width, pg.rect.height))
    # --- box
    boxes = sorted((d for d in dr if kind(d) == "qu"), key=lambda d: d["rect"].x0)
    if boxes:
        res = []
        for bx in boxes:
            r = bx["rect"]
            cx = (r.x0 + r.x1) / 2
            med = [d["rect"] for d in dr if kind(d) == "l" and abs(d["rect"].x0 - r.x0) < .01 and abs(d["rect"].x1 - r.x1) < .01
                   and d["rect"].height < 1e-6 and r.y0 - .05 <= d["rect"].y0 <= r.y1 + .05][0]
            vert = [d["rect"] for d in dr if kind(d) == "l" and abs(d["rect"].x0 - cx) < .01 and d["rect"].width < 1e-6]
            low = [w for w in vert if abs(w.y0 - r.y1) < .01][0]
            high = [w for w in vert if abs(w.y1 - r.y0) < .01][0]
            fl = sorted(v((d["rect"].y0 + d["rect"].y1) / 2) for d in dr if kind(d) == "c" and r.x0 <= d["rect"].x0 <= r.x1)
            res.append(dict(Q1=v(r.y1), Q3=v(r.y0), med=v(med.y0), lo=v(low.y1), hi=v(high.y0), fl=fl))
        out["boxes"] = res
        return out
    # --- barre
    bars = sorted((d for d in dr if kind(d) == "re" and d.get("color") == (0.0, 0.0, 0.0) and d["rect"].width > 20), key=lambda d: d["rect"].x0)
    eb = sorted((d["rect"] for d in dr if kind(d) == "l" and d["rect"].width < 1e-6 and abs((d.get("width") or 0) - 1.5) < 1e-3),
                key=lambda r: r.x0)
    caps = sorted((d["rect"] for d in dr if kind(d) == "l" and d["rect"].height < 1e-6 and abs((d.get("width") or 0) - 1.0) < 1e-3
                   and d.get("fill") == (0.0, 0.0, 0.0) and 5 < d["rect"].width < 15), key=lambda r: r.x0)
    refs = {}
    for d in dr:
        if kind(d) == "l" and d["rect"].height < 1e-6 and d["rect"].width > 0.9 * ax.width and (d.get("width") or 0) == 2.0:
            refs["red" if d["color"][0] == 1.0 else "green"] = v(d["rect"].y0)
    res = []
    for bx in bars:
        r = bx["rect"]
        cx = (r.x0 + r.x1) / 2
        e = [x for x in eb if abs(x.x0 - cx) < .05][0]
        cp = [x for x in caps if abs((x.x0 + x.x1) / 2 - cx) < .05]
        res.append(dict(top=v(r.y0), err_lo=v(e.y1), err_hi=v(e.y0), cap_w=sorted(round(c.width, 1) for c in cp),
                        fill=tuple(round(c, 2) for c in bx["fill"])))
    out["bars"], out["refs"] = res, refs
    return out


def compare(p, q):
    """Scarto massimo (unita' di dato) fra due parse; None se la struttura differisce."""
    notes, dev = [], 0.0
    if p["texts"] != q["texts"]:
        notes.append("testo diverso")
    if p["offset_label"] != q["offset_label"] or p["exp"] != q["exp"]:
        notes.append("etichetta dell'esponente diversa")
    if max(abs(p["page"][0] - q["page"][0]), abs(p["page"][1] - q["page"][1])) > 0.1:
        notes.append(f"dimensione pagina diversa {p['page']} vs {q['page']}")
    for k in ("boxes", "bars"):
        if (k in p) != (k in q):
            return None, ["struttura diversa"]
    if "boxes" in p:
        for a, b in zip(p["boxes"], q["boxes"]):
            dev = max(dev, *(abs(a[k] - b[k]) for k in ("Q1", "Q3", "med", "lo", "hi")))
            if len(a["fl"]) != len(b["fl"]):
                notes.append(f"outlier {len(a['fl'])} vs {len(b['fl'])}")
            else:
                dev = max([dev] + [abs(x - y) for x, y in zip(a["fl"], b["fl"])])
    else:
        if len(p["bars"]) != len(q["bars"]):
            return None, ["numero di barre diverso"]
        for a, b in zip(p["bars"], q["bars"]):
            dev = max(dev, abs(a["top"] - b["top"]), abs(a["err_lo"] - b["err_lo"]), abs(a["err_hi"] - b["err_hi"]))
            if a["fill"] != b["fill"] or a["cap_w"] != b["cap_w"]:
                notes.append("colore/cappucci diversi")
        if set(p["refs"]) != set(q["refs"]):
            notes.append("linee di riferimento diverse")
        else:
            dev = max([dev] + [abs(p["refs"][k] - q["refs"][k]) for k in p["refs"]])
        dev = max(dev, abs(p["ylim_top"] - q["ylim_top"]))
    return dev, notes


def reference_check():
    """Dati sottostanti contro verifica_figure_multiseed.json. Il JSON arrotonda a 4 decimali
    (accuratezze, sd) e a 6 (MSE): lo scarto ammesso e' mezza unita' dell'ultima cifra."""
    j = json.load(open(os.path.join(ROOT, "experiments", "analisi", "verifica_figure_multiseed.json")))
    worst = dict(acc=0.0, sd_acc=0.0, mse=0.0, sd_mse=0.0, true_acc_avg=0.0)
    problems = []
    for dp in DATASETS:
        seeds = [42] + [s for s in dp.other_seeds if s not in EXCLUDED_SEEDS.get(dp.name, [])]
        ref = j[dp.name]
        if sorted(ref["seeds_used"]) != sorted(seeds) or ref["n_seeds"] != len(seeds):
            problems.append(f"{dp.name}: seed {sorted(seeds)} contro {ref['seeds_used']}")
        unb = sorted(p for p in discover_profiles(dp.seed42_dir) if p.startswith("unbalanced"))
        tests = []
        for s in seeds:
            t = pd.read_csv(seed_dir_for(dp, s).parent / "test_set.csv")
            tests.append(float((t["actual"] == t["predicted"]).mean()))
        worst["acc"] = max(worst["acc"], abs(np.mean(tests) - ref["fig2"]["test_line"]) - 0.0005)
        for pf, jp in zip(["uniform", "random"] + unb, ref["profiles"]):
            fr = [pd.read_csv(seed_dir_for(dp, s) / f"results_{pf}_sample_size_50.csv") for s in seeds]
            ps = np.array([f["true_acc"].mean() for f in fr])
            b = ref["fig2"]["bars"][jp]
            worst["acc"] = max(worst["acc"], abs(ps.mean() - b["mean"]))
            worst["sd_acc"] = max(worst["sd_acc"], abs(ps.std(ddof=1) - b["std_across_seeds"]))
            f3, f4 = ref["profiles"][jp]["fig3"], ref["profiles"][jp]["fig4"]
            pooled = pd.concat(fr, ignore_index=True)
            worst["true_acc_avg"] = max(worst["true_acc_avg"], abs(pooled["true_acc"].mean() - f3["true_acc_avg"]))
            if len(pooled) != f3["n_points_per_box"]:
                problems.append(f"{dp.name}/{pf}: {len(pooled)} punti contro {f3['n_points_per_box']}")
            mse = np.array([[((f[f"acc_{k}"] - f["true_acc"]) ** 2).mean() for k in (1, 2, 3)] for f in fr])
            for i in range(3):
                worst["mse"] = max(worst["mse"], abs(mse.mean(axis=0)[i] - f4["mse_mean"][str(i + 1)]))
                worst["sd_mse"] = max(worst["sd_mse"], abs(mse.std(axis=0, ddof=1)[i] - f4["mse_std_across_seeds"][str(i + 1)]))
            if int(np.argmin(mse.mean(axis=0))) + 1 != f4["winner_strategy"]:
                problems.append(f"{dp.name}/{pf}: strategia vincente diversa")
    lim = dict(acc=5.5e-5, sd_acc=5.5e-5, mse=5.5e-7, sd_mse=5.5e-7, true_acc_avg=5.5e-5)
    bad = [k for k in worst if worst[k] > lim[k]]
    print("Dati contro verifica_figure_multiseed.json (20 combinazioni, 5 dataset):")
    for k in worst:
        print(f"    {k:14s} scarto max {worst[k]:.2e}  (ammesso {lim[k]:.1e})")
    for pr in problems:
        print("    PROBLEMA:", pr)
    return not bad and not problems


def main():
    ref_ok = reference_check()
    print()
    rows = []
    for ds, sub in FIG_DIR.items():
        for fn in sorted(os.listdir(os.path.join(PUB, sub))):
            if not fn.endswith(".pdf"):
                continue
            pp, rp = os.path.join(PUB, sub, fn), os.path.join(REC, sub, fn)
            if not os.path.exists(rp):
                rows.append((ds, fn, "MANCA", None, None, [])); continue
            a = parse(pp)
            b = parse(rp, exp=a["exp"])
            dev, notes = compare(a, b)
            pt = None if dev is None else dev / a["per_pt"]
            ok = dev is not None and not notes and pt <= PT_TOL
            rows.append((ds, fn, "OK" if ok else "FALLISCE", dev, pt, notes))
    print(f"{'dataset':20s}{'figura':36s}{'esito':9s}{'scarto max (dato)':>19s}{'scarto max (pt)':>17s}  note")
    for ds, fn, es, dev, pt, nt in rows:
        print(f"{ds:20s}{fn:36s}{es:9s}{'' if dev is None else f'{dev:.5f}':>19s}{'' if pt is None else f'{pt:.2f}':>17s}  {'; '.join(nt)}")
    bad = [r for r in rows if r[2] != "OK"]
    box = [r for r in rows if r[1].endswith("_boxplot.pdf")]
    print(f"\nboxplot: {sum(r[2]=='OK' for r in box)}/{len(box)} entro {PT_TOL} pt; "
          f"barre: {sum(r[2]=='OK' for r in rows if not r[1].endswith('_boxplot.pdf'))}/{len(rows)-len(box)}; "
          f"scarto massimo in pt su tutte: {max(r[4] for r in rows if r[4] is not None):.2f}")
    sys.exit(1 if bad or not ref_ok else 0)


if __name__ == "__main__":
    main()
