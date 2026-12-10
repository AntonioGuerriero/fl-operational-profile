"""
Lancia la campagna completa RQ4 v3 (vedi pipeline_v3.py) su tutti i dataset
(o un sottoinsieme, via --datasets). Output: results/finetune_results_N<n>_v3.csv
— MAI v1 (finetune_results_N3.csv) o v2 (finetune_results_N3_v2.csv), che
restano invariati.

R3: il numero di righe atteso per (dataset, seed, client, braccio) si
    calcola dai seed DICHIARATI (--datasets/spec.all_seeds()), non da quelli
    presenti nel CSV finale. Covertype seed=3 (training degenere) deve
    essere sempre assente, verificato esplicitamente.
R4/N1/N2: ogni (dataset, seed, n_reps) scrive una parte
    results/partial_v3/<dataset>_seed<N>_r<n_reps>.csv + un file
    .meta.json accanto (SHA-256 di pipeline_v3.py/pipeline_core.py/
    dataset_specs.py, dataclasses.asdict della config completa, elenco
    ordinato delle colonne). Una parte viene riusata SOLO se esiste il suo
    .meta.json e tutti e tre i campi coincidono con quelli correnti — una
    parte senza .meta.json non e' mai riusata. Se il fingerprint coincide ma
    il conteggio di righe no, ci si FERMA con un errore invece di
    sovrascrivere (potrebbe essere una parte scritta a meta', non va persa
    in silenzio). Il nome della parte include n_reps: un rilancio con
    n_reps diverso non puo' mai sovrascrivere una parte con un altro n_reps.
R5: -O disattiva gli assert Python, ma qui non ne restano (vedi
    UnprotectedPropertyError in pipeline_v3.py) — il blocco sotto e' comunque
    un controllo di sicurezza in piu' (assert interni di librerie terze).
R11: num_clients deve essere 3 (vedi motivazione in pipeline_v3.py).
N7: log di inizio/fine/durata per ogni (dataset, seed) effettivamente
    eseguito, e durata totale a fine campagna.
N8: verify_expected_rows gira PRIMA di scrivere il CSV aggregato finale;
    un risultato vuoto da' un errore esplicito invece di un AttributeError
    dentro verify_expected_rows.
N10: un .meta.json assente, illeggibile, corrotto o di tipo sbagliato vale
     come assente (mai un traceback che ferma la campagna). Il meta si
     scrive PRIMA del CSV, atomicamente (file temporaneo + os.replace), e
     un CSV vecchio viene rimosso PRIMA di avviare il calcolo — mai un CSV
     vecchio abbinato a un meta nuovo.
N11: _fingerprint_diff itera sull'unione delle chiavi vecchie/nuove (non
     solo quelle nuove), cosi' il messaggio di log non puo' risultare vuoto
     quando i due fingerprint sono in realta' diversi.

Dopo la prima campagna completa (17h): print() bufferizza a blocchi, non
per riga, quando stdout e' rediretto su file — il log restava quasi vuoto
per ore anche a campagna sana, l'unico segnale reale erano i file su disco.
log=_log_flush (pipeline_v3.py) forza flush=True su ogni riga di log.

Limite noto, non risolto qui: il fingerprint copre codice e configurazione,
non gli ARTEFATTI DI INGRESSO (pesi round5, CSV di RQ1-RQ3).

Esempi:
    python run_campaign_v3.py                              # tutti e 5, N=3
    python run_campaign_v3.py --datasets Covertype Sentiment140
"""
import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if not __debug__:
    raise RuntimeError(
        "Non eseguire con python -O: disattiva gli assert (anche quelli interni "
        "a librerie terze come pandas/numpy), che qui non sono l'unica rete di "
        "sicurezza ma restano una protezione aggiuntiva prevista."
    )

import pandas as pd

from dataset_specs import ALL_DATASETS, DATASETS_BY_NAME
from pipeline_core import DegenerateModelError
from pipeline_v3 import CampaignConfigV3, ROW_COLUMNS, _log_flush, run_seed_campaign_v3

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(MODULE_DIR, "results")
PARTIAL_DIR = os.path.join(RESULTS_DIR, "partial_v3")
SOURCE_FILES = ("pipeline_v3.py", "pipeline_core.py", "dataset_specs.py")


def _source_hashes():
    """SHA-256 dei tre file sorgente da cui dipende il risultato (N1)."""
    out = {}
    for fname in SOURCE_FILES:
        with open(os.path.join(MODULE_DIR, fname), "rb") as f:
            out[fname] = hashlib.sha256(f.read()).hexdigest()
    return out


def _current_fingerprint(config):
    """Il round-trip json.dumps/json.loads normalizza le tuple di
    dataclasses.asdict(config) (es. arms, profile_cycle) in liste — la
    stessa forma in cui tornano da un .meta.json riletto da disco. Senza
    questo, il confronto in _fingerprint_diff troverebbe SEMPRE una
    'differenza' fittizia (tupla vs lista con lo stesso contenuto)."""
    fp = {
        "source_hashes": _source_hashes(),
        "config": dataclasses.asdict(config),
        "columns": list(ROW_COLUMNS),
    }
    return json.loads(json.dumps(fp))


def _partial_paths(dataset_name, seed, n_reps):
    """N2: il nome della parte include n_reps — un rilancio con n_reps
    diverso non tocca mai la parte di un altro n_reps."""
    base = f"{dataset_name}_seed{seed}_r{n_reps}"
    return (
        os.path.join(PARTIAL_DIR, base + ".csv"),
        os.path.join(PARTIAL_DIR, base + ".meta.json"),
    )


def _load_meta(meta_path):
    """N10: un meta assente, illeggibile, corrotto o di tipo sbagliato vale
    come assente — deve far rifare la parte, mai far morire la campagna con
    un traceback. json.JSONDecodeError e' una sottoclasse di ValueError, ma
    la si intercetta esplicitamente per chiarezza."""
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _atomic_write_text(path, text):
    """File temporaneo nella stessa cartella + os.replace: o il file finale
    e' completo e valido, o non esiste affatto — mai a meta' scritto (N10)."""
    tmp_path = path + f".tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _fingerprint_diff(old_meta, new_fp):
    """Elenco di descrizioni di cosa e' cambiato fra old_meta e new_fp;
    lista vuota se identici (N1: 'dicendo in log quale campo e' cambiato').
    N11: itera sull'unione delle chiavi (non solo quelle di new_fp), cosi'
    una chiave presente SOLO nel meta vecchio (es. rimossa da uno schema
    piu' recente) viene rilevata comunque — il messaggio non puo' risultare
    vuoto quando i due dict sono in realta' diversi."""
    diffs = []
    old_hashes = old_meta.get("source_hashes", {})
    new_hashes = new_fp["source_hashes"]
    for fname in sorted(set(old_hashes) | set(new_hashes)):
        if old_hashes.get(fname) != new_hashes.get(fname):
            diffs.append(f"hash di {fname} cambiato")
    old_cfg = old_meta.get("config", {})
    new_cfg = new_fp["config"]
    if old_cfg != new_cfg:
        changed = sorted(k for k in (set(old_cfg) | set(new_cfg)) if old_cfg.get(k) != new_cfg.get(k))
        diffs.append(f"config cambiata: {changed}")
    if old_meta.get("columns") != new_fp["columns"]:
        diffs.append("elenco colonne cambiato")
    return diffs


def _expected_rows_per_seed(config):
    return config.num_clients * config.n_reps * len(config.arms)


def run_with_resume(specs, seeds_by_dataset, config, log=_log_flush):
    """R4/N1/N2: scrive una parte verificata per (dataset, seed, n_reps) in
    PARTIAL_DIR, con .meta.json accanto. Riusa una parte solo se il suo
    .meta.json esiste ed e' identico al fingerprint corrente; se il
    fingerprint e' identico ma il conteggio di righe no, si ferma con un
    errore (non sovrascrive). N7: logga inizio/fine/durata per ogni seed
    effettivamente eseguito."""
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    expected_per_seed = _expected_rows_per_seed(config)
    current_fp = _current_fingerprint(config)
    skipped = []
    completed_paths = []
    timings = []

    for spec in specs:
        seeds = seeds_by_dataset.get(spec.name, spec.all_seeds())
        for seed in seeds:
            csv_path, meta_path = _partial_paths(spec.name, seed, config.n_reps)

            if os.path.exists(csv_path):
                old_meta = _load_meta(meta_path)
                if old_meta is None:
                    log(f"[{spec.name} seed={seed}] parte senza .meta.json: mai riusabile (N1), rifaccio")
                else:
                    diffs = _fingerprint_diff(old_meta, current_fp)
                    if diffs:
                        log(f"[{spec.name} seed={seed}] fingerprint diverso ({'; '.join(diffs)}): rifaccio")
                    else:
                        existing = pd.read_csv(csv_path)
                        if len(existing) == expected_per_seed:
                            log(f"[{spec.name} seed={seed}] parte gia' completa e verificata "
                                f"({len(existing)} righe), fingerprint invariato — salto")
                            completed_paths.append(csv_path)
                            continue
                        # N2: fingerprint identico ma conteggio no -> errore, mai sovrascrivere in automatico.
                        raise RuntimeError(
                            f"[{spec.name} seed={seed}] {csv_path}: fingerprint invariato ma "
                            f"{len(existing)} righe, attese {expected_per_seed}. Non sovrascrivo "
                            f"automaticamente: la parte va ispezionata a mano (scrittura interrotta?)."
                        )

            # N10: il meta si scrive PRIMA del CSV, in modo atomico (file
            # temporaneo + os.replace), e un eventuale CSV vecchio (di una
            # parte che si sta rifacendo) viene rimosso qui, PRIMA di avviare
            # il calcolo — non dopo aver scritto il CSV nuovo. Cosi', se il
            # processo muore durante il calcolo o la scrittura del CSV, lo
            # stato su disco e' sempre "meta nuovo presente, CSV assente":
            # mai un CSV VECCHIO (con contenuto di una config diversa) che
            # per puro caso ha il conteggio di righe giusto e verrebbe
            # riusato per sbaglio con un meta ormai aggiornato.
            if os.path.exists(csv_path):
                os.remove(csv_path)
            _atomic_write_text(meta_path, json.dumps(current_fp, indent=2, sort_keys=True))

            t_start = time.time()
            t_start_str = datetime.now().isoformat(timespec="seconds")
            log(f"[{spec.name} seed={seed}] inizio {t_start_str}")
            try:
                rows = run_seed_campaign_v3(spec, seed, config, log=log)
            except DegenerateModelError as e:
                skipped.append((spec.name, seed, str(e)))
                continue

            if len(rows) != expected_per_seed:
                raise RuntimeError(
                    f"[{spec.name} seed={seed}] {len(rows)} righe prodotte, attese "
                    f"{expected_per_seed} ({config.num_clients} client x {config.n_reps} "
                    f"rip. x {len(config.arms)} bracci) — non scrivo la parte incompleta."
                )
            df_part = pd.DataFrame(rows)
            _atomic_write_text(csv_path, df_part.to_csv(index=False))

            t_end = time.time()
            t_end_str = datetime.now().isoformat(timespec="seconds")
            duration = t_end - t_start
            log(f"[{spec.name} seed={seed}] fine {t_end_str}, durata {duration:.0f}s "
                f"— parte scritta: {csv_path} ({len(df_part)} righe)")
            timings.append((spec.name, seed, duration))
            completed_paths.append(csv_path)

    return completed_paths, skipped, timings


def verify_expected_rows(df, specs, seeds_by_dataset, config, skipped):
    """R3: il numero atteso si calcola dai seed DICHIARATI (seeds_by_dataset
    o spec.all_seeds()), non da quelli effettivamente presenti in df. N8:
    il chiamante deve garantire che df non sia vuoto PRIMA di chiamare
    questa funzione (qui si assume che le colonne attese esistano)."""
    skipped_set = {(d, s) for d, s, _ in skipped}
    for spec in specs:
        declared_seeds = seeds_by_dataset.get(spec.name, spec.all_seeds())
        for seed in declared_seeds:
            sub_seed = df[(df.dataset == spec.name) & (df.seed == seed)]
            if (spec.name, seed) in skipped_set:
                if len(sub_seed) != 0:
                    raise RuntimeError(
                        f"{spec.name} seed={seed}: dichiarato saltato per sanity-check ma "
                        f"presente nel CSV finale ({len(sub_seed)} righe)"
                    )
                continue
            if len(sub_seed) == 0:
                raise RuntimeError(
                    f"{spec.name} seed={seed}: dichiarato ma assente dal CSV finale, "
                    f"e non risulta saltato per sanity-check"
                )
            for client_id in range(config.num_clients):
                for arm in config.arms:
                    n = len(sub_seed[(sub_seed.client_id == client_id) & (sub_seed.arm == arm)])
                    if n != config.n_reps:
                        raise RuntimeError(
                            f"{spec.name} seed={seed} client={client_id} arm={arm}: "
                            f"{n} righe, attese {config.n_reps}"
                        )
    # Covertype seed 3 (training degenere, sanity_check.json) deve essere
    # sempre assente, a prescindere da cosa e' stato dichiarato in input.
    if any(s.name == "Covertype" for s in specs):
        cov3 = df[(df.dataset == "Covertype") & (df.seed == 3)]
        if len(cov3) != 0:
            raise RuntimeError(
                f"Covertype seed=3 presente nel CSV ({len(cov3)} righe): deve essere "
                f"escluso (training degenere)"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--n-reps", type=int, default=30)
    parser.add_argument("--datasets", nargs="+", default=None,
                         help="Sottoinsieme di dataset (default: tutti e 5)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.num_clients != 3:
        raise RuntimeError(
            f"--num-clients {args.num_clients}: il disegno v3 e' verificato solo per "
            f"num_clients=3 (vedi UnprotectedPropertyError in pipeline_v3.py, R11)."
        )

    config = replace(CampaignConfigV3(), num_clients=args.num_clients, n_reps=args.n_reps)
    specs = [DATASETS_BY_NAME[n] for n in args.datasets] if args.datasets else ALL_DATASETS
    seeds_by_dataset = {s.name: s.all_seeds() for s in specs}

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = args.out or os.path.join(RESULTS_DIR, f"finetune_results_N{args.num_clients}_v3.csv")
    out_name = os.path.basename(out_csv)
    if out_name in ("finetune_results_N3.csv", "finetune_results_N3_v2.csv") or "_v2" in out_name:
        raise RuntimeError(f"nome di output sospetto, sembra puntare a v1/v2: {out_csv}")

    t0_total = time.time()
    completed_paths, skipped, timings = run_with_resume(specs, seeds_by_dataset, config)
    total_duration = time.time() - t0_total

    df = (pd.concat([pd.read_csv(p) for p in completed_paths], ignore_index=True)
          if completed_paths else pd.DataFrame())

    # N8: messaggio esplicito su DataFrame vuoto, prima che verify_expected_rows
    # tenti df.dataset e fallisca con un AttributeError poco leggibile.
    if df.empty:
        raise RuntimeError(
            "Nessuna riga prodotta da nessun (dataset, seed) dichiarato: "
            f"completed_paths={completed_paths}, skipped={[(d, s) for d, s, _ in skipped]}. "
            f"Non scrivo {out_csv}, controlla i log sopra."
        )

    # N8: verifica PRIMA di scrivere il CSV aggregato finale.
    verify_expected_rows(df, specs, seeds_by_dataset, config, skipped)
    df.to_csv(out_csv, index=False)

    _log_flush(f"Verifica righe attese: OK ({len(df)} righe totali in {out_csv})")
    _log_flush(f"Seed saltati per sanity-check: {[(d, s) for d, s, _ in skipped]}")
    _log_flush(f"Seed effettivamente eseguiti in questa invocazione: {len(timings)} "
               f"({', '.join(f'{d}/seed{s}:{dur:.0f}s' for d, s, dur in timings)})")
    _log_flush(f"Durata totale di questa invocazione: {total_duration:.0f}s")


if __name__ == "__main__":
    main()
