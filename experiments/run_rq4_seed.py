#!/usr/bin/env python3
"""
Recomputes the RQ4 campaign (v3) for ONE (dataset, seed) from the round-5 weights and, on request, compares it
CELL BY CELL with the committed rows of finetune_results_N3_v3.csv (exact float equality, NaN with NaN). The full
campaign (run_campaign_v3.py, about 17 h measured) does nothing more than repeat this for every (dataset, seed).

Prerequisites in the root: saved_model/round5 and the seed's test_set.csv / operational_set.csv (outputs of phase 2
of run_pipeline.py), the tokenizer for the text datasets, covertype.csv for Covertype. The code
(finetune_operational/) is the one under the given root: the data root is --root (FLOP_ROOT).

  python3 run_rq4_seed.py DATASET SEED [--root ROOT] [--out CSV] [--compare-csv COMMITTED_CSV]
  DATASET: CIFAR10 FMNIST Covertype FinancialSentiment Sentiment140
Exits with 1 if the rows differ.
"""
import argparse
import io
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("seed", type=int)
    ap.add_argument("--root", default=str(HERE.parent))
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare-csv", default=None)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    os.environ["FLOP_ROOT"] = str(root)
    if "NLTK_DATA" not in os.environ and (root / "nltk_data").is_dir():       # stopword inglesi (Financial Sentiment)
        os.environ["NLTK_DATA"] = str(root / "nltk_data")
    sys.path.insert(0, str(root / "finetune_operational"))
    import pandas as pd
    from dataset_specs import DATASETS_BY_NAME
    from pipeline_v3 import CampaignConfigV3, run_seed_campaign_v3

    spec = DATASETS_BY_NAME[a.dataset]
    t0 = time.time()
    df = pd.DataFrame(run_seed_campaign_v3(spec, a.seed, CampaignConfigV3()))
    dt = time.time() - t0
    print(f"[RQ4 {a.dataset} seed={a.seed}] {len(df)} righe in {dt:.0f} s", flush=True)
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"scritto {a.out}")
    if not a.compare_csv:
        return 0

    df = pd.read_csv(io.StringIO(df.to_csv(index=False)))        # stessa strada dei valori committati: CSV scritto e riletto
    ref = pd.read_csv(a.compare_csv)
    ref = ref[(ref.dataset == a.dataset) & (ref.seed == a.seed)]
    if len(ref) == 0:
        print(f"ERRORE: nessuna riga committata per ({a.dataset}, {a.seed}) in {a.compare_csv}")
        return 1
    keys = [k for k in ("client_id", "profile", "arm", "rep") if k in df.columns and k in ref.columns]
    if list(df.columns) != list(ref.columns):
        print(f"DIVERSO: colonne {list(df.columns)} contro {list(ref.columns)}")
        return 1
    new = df.sort_values(keys).reset_index(drop=True)
    old = ref.sort_values(keys).reset_index(drop=True)
    if len(new) != len(old):
        print(f"DIVERSO: {len(new)} righe ricalcolate contro {len(old)} committate")
        return 1
    same = 0
    bad = []
    for c in old.columns:
        eq = (new[c] == old[c]) | (new[c].isna() & old[c].isna())
        same += int(eq.sum())
        if not eq.all():
            bad.append((c, int((~eq).sum())))
    tot = len(old) * len(old.columns)
    print(f"[RQ4 {a.dataset} seed={a.seed}] celle identiche {same}/{tot} (righe {len(old)})")
    if bad:
        print("DIVERSO nelle colonne: " + ", ".join(f"{c} ({n} celle)" for c, n in bad[:8]))
        return 1
    print("IDENTICO alle righe committate, cella per cella")
    return 0


if __name__ == "__main__":
    sys.exit(main())
