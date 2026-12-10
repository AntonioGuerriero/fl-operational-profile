"""
Ricalcolo dei test statistici RQ2 (Metodo I vs Metodo II) con l'unita' di
replica corretta: il SEED, non la singola ripetizione. Le 30 ripetizioni
dentro un seed condividono lo stesso modello addestrato (stessi pesi, stesso
partizionamento locale) — non sono repliche indipendenti, sono misure
ripetute dello stesso modello. Trattarle come 150 osservazioni indipendenti
pseudo-replica e produce p-value artificialmente piccoli.

Procedura per ciascuna combinazione (dataset, profilo):
  1. Per ogni seed: d[seed] = mean(ED_1 - ED_2) sulle sue 30 righe (media
     delle differenze appaiate riga per riga, non differenza delle medie).
  2. Il vettore d ha un elemento per seed (5, o 4 per Covertype).
  3. Test: scipy.stats.ttest_1samp(d, 0). Nessun pre-test di normalita'
     (Shapiro non ha potenza utile a n=5) e nessun Wilcoxon (il p-value
     bilaterale minimo del signed-rank a n=5 e' 2/2^5=0.0625, a n=4 e'
     2/2^4=0.125: non puo' mai risultare significativo a 0.05).

Uso:
    python compute_rq2_stats.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATASETS, EXCLUDED_SEEDS, ALPHA, REFERENCE_TABLE, REFERENCE_TOLERANCE, OUT_DIR, PROJECT_ROOT


def discover_profiles(seed42_dir):
    """Scopre i profili disponibili dal filesystem (nessuna lista scritta a
    mano): un profilo per ciascun file results_<profilo>_sample_size_50.csv
    nella cartella del seed 42."""
    pattern = os.path.join(str(seed42_dir), "results_*_sample_size_50.csv")
    profiles = []
    for fp in sorted(glob.glob(pattern)):
        m = re.match(r"results_(.+)_sample_size_50\.csv$", os.path.basename(fp))
        if m:
            profiles.append(m.group(1))
    return profiles


def seed_dir_for(dataset_paths, seed):
    if seed == 42:
        return dataset_paths.seed42_dir
    return dataset_paths.multiseed_dir / f"seed_{seed}" / "operational_samples"


def load_all_rows():
    """Costruisce il dettaglio per (dataset, profilo, seed), con source_dir
    tracciato riga per riga, e verifica gli assert richiesti man mano."""
    detail_rows = []
    for dp in DATASETS:
        excluded = set(EXCLUDED_SEEDS.get(dp.name, []))
        seeds = [42] + [s for s in dp.other_seeds if s not in excluded]
        profiles = discover_profiles(dp.seed42_dir)
        assert len(profiles) == 4, (
            f"{dp.name}: attesi 4 profili, trovati {len(profiles)} ({profiles})"
        )

        for profile in profiles:
            seed_frames = {}
            for seed in seeds:
                sd = seed_dir_for(dp, seed)
                fp = sd / f"results_{profile}_sample_size_50.csv"
                assert fp.exists(), f"file mancante: {fp}"
                df = pd.read_csv(fp)
                assert len(df) == 30, (
                    f"{dp.name}/{profile}/seed_{seed}: attese 30 righe, trovate {len(df)} in {fp}"
                )
                seed_frames[seed] = (df, fp)

            # Controllo duplicati: un intero FILE riusato per due seed per
            # errore produrrebbe ~30/30 righe (tutte le 7 colonne) identiche
            # fra i due seed. Con poche classi (es. Sentiment140, 2 classi) e
            # true_acc quantizzata su 200 esempi, qualche riga puo' combaciare
            # per puro caso: si flagga solo una sovrapposizione ampia
            # (>=50% delle righe), non un singolo match isolato.
            cols = ["true_acc", "acc_1", "acc_2", "acc_3", "ED_1", "ED_2", "ED_3"]
            for s1, (df1, fp1) in seed_frames.items():
                for s2, (df2, fp2) in seed_frames.items():
                    if s2 <= s1:
                        continue
                    keys1 = set(map(tuple, df1[cols].round(10).values.tolist()))
                    keys2 = set(map(tuple, df2[cols].round(10).values.tolist()))
                    overlap = len(keys1 & keys2)
                    if overlap >= 15:
                        raise AssertionError(
                            f"{dp.name}/{profile}: {overlap}/30 righe identiche fra seed {s1} "
                            f"({fp1}) e seed {s2} ({fp2}) — probabile duplicazione file"
                        )

            for seed, (df, fp) in seed_frames.items():
                mean_ed1 = df["ED_1"].mean()
                mean_ed2 = df["ED_2"].mean()
                detail_rows.append({
                    "dataset": dp.name, "profile": profile, "seed": seed,
                    "mean_ED1": mean_ed1, "mean_ED2": mean_ed2,
                    "mean_diff": (df["ED_1"] - df["ED_2"]).mean(),
                    "winner_seed": "I" if mean_ed1 < mean_ed2 else "II",
                    "source_dir": fp.relative_to(PROJECT_ROOT).as_posix(),      # relativo alla radice del progetto (niente percorsi della macchina)
                })
    return pd.DataFrame(detail_rows)


def compute_combination_stats(detail_df):
    rows = []
    for (dataset, profile), g in detail_df.groupby(["dataset", "profile"], sort=False):
        d = g["mean_diff"].values
        n = len(d)
        mean_diff = float(np.mean(d))
        sd = float(np.std(d, ddof=1))
        se = sd / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_low, ci_high = mean_diff - t_crit * se, mean_diff + t_crit * se

        t_stat, p_value = stats.ttest_1samp(d, 0.0)
        winner = "I" if mean_diff < 0 else "II"
        agreeing = int((g["winner_seed"] == winner).sum())

        rows.append({
            "dataset": dataset, "profile": profile, "n_seeds": n,
            "mean_diff": mean_diff, "ci95_low": ci_low, "ci95_high": ci_high,
            "t_stat": t_stat, "p_value": p_value, "significant": bool(p_value < ALPHA),
            "winner": winner, "seeds_agreeing": f"{agreeing}/{n}",
            "ED1_mean": g["mean_ED1"].mean(), "ED2_mean": g["mean_ED2"].mean(),
        })
    return pd.DataFrame(rows)


def regression_check(summary_df):
    """Le medie ED1_mean/ED2_mean qui calcolate devono coincidere entro
    REFERENCE_TOLERANCE con ED1_obs_mean/ED2_obs_mean di
    partB_bias_variance_table.csv (gia' verificato contro la tabella del
    paper) -- se non coincidono, uno dei due file non e' quello
    che crediamo."""
    ref = pd.read_csv(REFERENCE_TABLE)
    merged = summary_df.merge(
        ref[["dataset", "profile", "ED1_obs_mean", "ED2_obs_mean"]],
        on=["dataset", "profile"], how="left", validate="one_to_one",
    )
    missing = merged[merged["ED1_obs_mean"].isna()]
    assert len(missing) == 0, f"combinazioni non trovate in {REFERENCE_TABLE}:\n{missing[['dataset','profile']]}"

    diff1 = (merged["ED1_mean"] - merged["ED1_obs_mean"]).abs()
    diff2 = (merged["ED2_mean"] - merged["ED2_obs_mean"]).abs()
    bad = merged[(diff1 > REFERENCE_TOLERANCE) | (diff2 > REFERENCE_TOLERANCE)]
    assert len(bad) == 0, (
        f"REGRESSIONE: {len(bad)} combinazioni non coincidono con {REFERENCE_TABLE} "
        f"entro {REFERENCE_TOLERANCE}:\n"
        f"{bad[['dataset','profile','ED1_mean','ED1_obs_mean','ED2_mean','ED2_obs_mean']].to_string(index=False)}"
    )
    print(f"Assert di regressione OK: ED1_mean/ED2_mean coincidono con {REFERENCE_TABLE.name} "
          f"entro {REFERENCE_TOLERANCE} su tutte le {len(merged)} combinazioni.")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    detail_df = load_all_rows()

    assert len(detail_df) == 5 * 4 * 5 - 4 * 1, (
        # 5 dataset x 4 profili x 5 seed, meno 4 profili x 1 seed escluso (Covertype)
        f"righe di dettaglio inattese: {len(detail_df)}"
    )
    detail_path = OUT_DIR / "rq2_seed_detail.csv"
    detail_df.to_csv(detail_path, index=False)
    print(f"Dettaglio per seed: {len(detail_df)} righe -> {detail_path}")

    summary_df = compute_combination_stats(detail_df)
    assert len(summary_df) == 20, f"attese 20 righe nel CSV finale, trovate {len(summary_df)}"
    assert summary_df[["mean_diff", "ci95_low", "ci95_high", "t_stat", "p_value"]].isna().sum().sum() == 0, \
        "trovati NaN nelle colonne del test"

    summary_path = OUT_DIR / "rq2_stats_seedlevel.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Riepilogo: {len(summary_df)} righe -> {summary_path}")

    regression_check(summary_df)

    pd.set_option("display.width", 200)
    print()
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
