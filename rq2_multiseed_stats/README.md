# Test RQ2 (Metodo I vs Metodo II) con l'unità di replica corretta

Modulo nuovo e separato da `statistics_.py` (non modificato, così come i suoi
output). Corregge un problema di pseudo-replicazione: `statistics_.py` lavora
su un solo seed; le analisi multi-seed successive avevano messo insieme le
150 righe (5 seed × 30 ripetizioni) trattandole come 150 osservazioni
indipendenti, ma le 30 ripetizioni dentro un seed condividono lo stesso
modello addestrato — non sono repliche indipendenti.

## Unità di replica

Il seed, non la ripetizione: seed diversi hanno inizializzazione pesi e
partizionamento locale diversi, quindi sono estrazioni indipendenti del
modello. n=5 per tutti i dataset tranne Covertype (n=4, seed 3 escluso —
training degenere, `experiments/tabular_covertype/rerun_multiseed/seed_3/sanity_check.json`).

## Procedura (per ciascuna delle 20 combinazioni dataset×profilo)

1. Per ogni seed: `d[seed] = mean(ED_1 - ED_2)` sulle sue 30 righe (media
   delle differenze appaiate riga per riga).
2. `scipy.stats.ttest_1samp(d, 0)` sul vettore `d` (5 o 4 elementi).
   Niente Shapiro-Wilk (non ha potenza utile a n=5) e niente Wilcoxon
   signed-rank (il p-value bilaterale minimo a n=5 è 2/2⁵=0.0625, a n=4 è
   2/2⁴=0.125 — non può mai risultare significativo a α=0.05, qualunque
   sia l'effetto reale).

## File

- `config.py` — path dei dataset, seed esclusi (espliciti, con la fonte
  documentata), soglia α, file di riferimento per l'assert di regressione.
- `compute_rq2_stats.py` — l'unico modulo di calcolo, parametrizzato per
  dataset (i profili sono scoperti dal filesystem via `glob`, non da una
  lista scritta a mano).
- `results/rq2_stats_seedlevel.csv` — 20 righe: `dataset, profile, n_seeds,
  mean_diff, ci95_low, ci95_high, t_stat, p_value, significant, winner,
  seeds_agreeing, ED1_mean, ED2_mean`.
- `results/rq2_seed_detail.csv` — 96 righe (20×5 − 4 per il seed escluso di
  Covertype): `dataset, profile, seed, mean_ED1, mean_ED2, mean_diff,
  winner_seed, source_dir` — `source_dir` è il path effettivo da cui quella
  riga è stata letta, relativo alla radice del progetto (prima era assoluto, con il percorso della macchina d'origine).

## Verifica di equivalenza rerun_v2 / rerun_multiseed

Documentata nei commenti di `config.py`. In sintesi: nessuna
`rerun_multiseed/seed_42/` esiste per Sentiment140, Financial Sentiment,
Covertype. Per Sentiment140/Financial Sentiment, `task.py`/`config.py`/
tokenizer/`text_cleaning.py` sono provatamente identici (mai toccati fra il
commit che ha prodotto `rerun_v2` e quello che ha prodotto
`rerun_multiseed`, md5 identico). Per Covertype, `task.py` è stato
modificato fra i due run (refactor `RANDOM_SEED`→`RUN_SEED`), ma il default
di `RUN_SEED` è `"42"` — lo stesso valore hardcoded prima del refactor — e
`rerun_v2/operational_samples/seed_info_evaluate_after_training_csv.json`
registra esplicitamente `"seed": 42`, confermando che il valore
effettivamente usato non è cambiato.

## Verifiche automatiche (assert)

- 4 profili per dataset (20 file per dataset, 100 in totale).
- 30 righe esatte per ogni file `results_<profilo>_sample_size_50.csv`.
- Nessuna sovrapposizione ampia (≥50% delle righe) fra i file di due seed
  diversi per la stessa combinazione (indicherebbe un file riusato per
  errore; un singolo match isolato non basta a far scattare l'assert,
  perché con poche classi — es. Sentiment140, 2 classi — e `true_acc`
  quantizzata su 200 esempi qualche coincidenza è attesa per puro caso).
- Esattamente 20 righe nel CSV finale, nessun NaN nelle colonne del test.
- Regressione: `ED1_mean`/`ED2_mean` coincidono entro 1e-4 con
  `ED1_obs_mean`/`ED2_obs_mean` di
  `experiments/analisi/partB_bias_variance_table.csv` (già verificato
  contro la tabella del paper) su tutte le 20 combinazioni.

## ED_3 / acc_3

Non usati da questo modulo. Verificato sui dati: `ED_3` è identico a `ED_1`
riga per riga (stessa formula: distanza fra profilo vero e profilo stimato
dalle etichette *predette*) — non è una terza stima del profilo, è un
duplicato. `acc_3` differisce da `acc_1`: pesa la stessa distribuzione
stimata con l'accuratezza per-classe del test set globale invece di
ricampionare 50 esempi freschi.
