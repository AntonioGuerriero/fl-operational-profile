#!/usr/bin/env python3
"""
Rigenera covertype.csv (581.012 righe, 188 MB), il dataset grezzo che test/task.py legge da disco con
pd.read_csv('covertype.csv'). Sono le due righe commentate in test/task.py (load_data e load_data_test):

    ds = pd.DataFrame(datasets.load_dataset("mstz/covertype", "covertype")['train'])
    ds.to_csv('covertype.csv', index=False)

Scarica "mstz/covertype" da Hugging Face (nessuna credenziale; con HF_HUB_OFFLINE=1 usa la cache locale).
La revisione NON e' fissata: il file prodotto e' quello committato (md5 ce30a27b651fb4127a986ef8619445e6)
per le revisioni verificate, elencate nel README del pacchetto.

Uso: python3 make_covertype_csv.py [--out PERCORSO]      (default: covertype.csv nella cartella di questo script)
"""
import argparse
import hashlib
import os

import datasets
import pandas as pd

MD5_COMMITTATO = "ce30a27b651fb4127a986ef8619445e6"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "covertype.csv"))
a = ap.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"{a.out} esiste gia': non lo sovrascrivo")
pd.DataFrame(datasets.load_dataset("mstz/covertype", "covertype")["train"]).to_csv(a.out, index=False)
md5 = hashlib.md5(open(a.out, "rb").read()).hexdigest()
print(f"scritto {a.out}: md5 {md5} " + ("(coincide col file committato)" if md5 == MD5_COMMITTATO else "(DIVERSO dal file committato)"))
