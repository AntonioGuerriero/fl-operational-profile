"""
RQ4 v3: ridisegno del braccio di fine-tuning locale (finetune_results_N3_v3.csv).
NON tocca pipeline_core.py / config.py: importa da li' solo le funzioni
invariate (caricamento modello, predizione, clonazione con pesi freschi,
distribuzione di classe, campionamento con quota+resto di A1), e ne riusa
DatasetSpec cosi' com'e'.

Differenze dal disegno v1/v2 (pipeline_core.py):
  - EVAL e W sono due insiemi distinti da 200 esempi ciascuno, non un unico
    EVAL da 150. EVAL e' estratto per primo dal pool operazionale secondo il
    profilo VERO del client; W e' estratto poi dal pool MENO EVAL, stesso
    profilo VERO: e' la finestra osservata dal nodo.
  - Campionamento di EVAL e W: quota per classe = int(total_size*pct),
    troncamento puro, NESSUNA redistribuzione del resto — stessa procedura
    di build_custom_test_set/evaluate_after_training_csv.py (RQ1-RQ3), non
    _sample_by_label di pipeline_core.py (che redistribuisce il resto). Le
    percentuali di dataset_specs.py sono scritte in centesimi, quindi
    200*pct e' sempre intero: la quota per classe e' sempre esatta senza
    bisogno di redistribuire nulla.
  - Il profilo stimato usato per A1 e per profile_deviation_from_train e'
    calcolato sulle predizioni di W, non di EVAL: EVAL resta un campione di
    misura mai usato per stimare il profilo del client (la regola di quota di A1 e' diversa da quella di
    EVAL/W, con redistribuzione del resto — non e' un'incoerenza, sono due
    procedure con scopi diversi, entrambe intenzionali).
  - Bracci: A0 (nessun fine-tuning), A1 (50 da W, stratificati per etichetta
    PREDETTA con le quote del profilo stimato), A2 (50 da W, campionamento
    uniforme, nessuna stratificazione). A_natural_pool_random e il pool
    grezzo NON sono implementati in questo disegno.
  - A1: se una classe stimata non ha abbastanza esempi in W, e' un
    fallimento esplicito (l'eccezione di _sample_by_label si propaga), non
    piu' un fallback silenzioso a campionamento casuale come in v1/v2.

Stime delle Strategie 1/2/3 (aggiunte dopo revisione indipendente, D1-D3):
  - Calcolate su EVAL, per tutte e tre le condizioni A0/A1/A2, usando le
    predizioni del modello DI QUELLA CONDIZIONE su EVAL e le etichette vere
    di EVAL come "etichettatura manuale simulata". MAI su W (contaminato
    dai 50 esempi di adattamento). Bersaglio dell'errore: true_acc_after
    (accuratezza vera su EVAL dello stesso modello).
  - Implementazione portata 1:1 da operational_samples/profiles_evaluation.py
    (RQ1-RQ3): _sample_according_op replica sample_according_op (quota per
    classe = int(total_size*pct), troncamento puro, RAISE se una quota non
    e' soddisfacibile — nessun fallback silenzioso). n_s1 e' quindi il
    numero EFFETTIVO di esempi usati da Strategia 1 (puo' essere <50 per
    troncamento, a differenza di EVAL/W dove le percentuali sono scelte
    apposta perche' 200*pct sia sempre intero: il profilo stimato da un
    modello reale non ha questa proprieta').
  - Strategia 3: nessun campionamento aggiuntivo, usa tutto EVAL. Due
    varianti: est_s3 pesa per le accuratezze-per-classe del modello GLOBALE
    NON ADATTATO sul test set (colonna principale, D2); est_s3_refreshed
    usa quelle del modello ADATTATO (riferimento). est_s3 ed est_s3_refreshed
    sono due stimatori distinti — non vanno mai mediati.
  - Generatore di Strategia 1 e di Strategia 2 indipendenti fra loro e dal
    braccio (N6, seconda revisione): stesso seme per A0/A1/A2 in una data
    ripetizione, quindi Strategia 2 estrae lo STESSO sotto-campione di EVAL
    nei tre bracci (confronto appaiato; il costo di etichettatura dichiarato
    per Strategia 2 resta 50 per nodo, non 150). Verificato a runtime
    (UnprotectedPropertyError se diverge) e da verify_strategies_v3.py.
    Il costo di etichettatura complessivo, se si usano anche le Strategie 1
    o 2, e' 50 (adattamento A1/A2) + 50 (stima) = 100, non 50.

Verifiche di robustezza aggiunte dopo revisione: R3, R4, R5, R10, R11 sono
in run_campaign_v3.py; qui: proprieta' non protette trasformate in raise,
generatori indipendenti per braccio/strategie, checksum dei pesi di base
sia sul modello (base_model) sia sulla lista numpy grezza (base_weights,
N5) — quest'ultima e' quella letta da ogni clonazione, una sua mutazione
in place corromperebbe tutti i cloni successivi senza che il checksum sul
solo modello se ne accorga.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from pipeline_core import (
    DegenerateModelError,
    _workdir,
    _fresh_import_task,
    _load_round5_weights,
    _build_model,
    _clone_model_with_weights,
    _to_array,
    _predict_labels,
    _class_distribution,
    _euclidean,
    _sample_by_label,
)

ARMS = ("A0", "A1", "A2")
STRATEGY_SAMPLE_SIZE = 50  # identico a sample_size di profiles_evaluation.py (RQ1-RQ3)


def _log_flush(*args, **kwargs):
    """print() bufferizza a blocchi (non per riga) quando stdout non e' un
    terminale, es. `python run_campaign_v3.py > file.log`: su una campagna
    da 17 ore l'unico modo di distinguere "sta lavorando" da "e' bloccato"
    diventava guardare i file su disco, non il log. flush=True forza la
    scrittura riga per riga."""
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)

# Elenco ordinato delle colonne prodotte da run_seed_campaign_v3 (N1): deve
# coincidere esattamente con le chiavi, nell'ordine, del dict aggiunto a
# `rows` — verificato a runtime sulla prima riga (vedi run_seed_campaign_v3),
# cosi' non puo' divergere in silenzio da un'edit futura. run_campaign_v3.py
# lo importa per scrivere/confrontare <parte>.meta.json senza dover eseguire
# la pipeline.
ROW_COLUMNS = (
    "dataset", "seed", "num_clients", "client_id", "profile", "arm", "rep",
    "n_label", "n_eval", "n_w", "label_class_dist", "estimated_profile",
    "train_class_dist", "true_acc_before", "true_acc_after", "true_acc_diff",
    "test_acc_before", "test_acc_after", "test_acc_diff",
    "profile_deviation_from_train", "est_s1", "est_s2", "est_s3",
    "est_s3_refreshed", "err_s1", "err_s2", "err_s3", "err_s3_refreshed",
    "n_s1", "n_s2", "finetune_lr", "finetune_epochs", "finetune_batch_size",
)


@dataclass
class CampaignConfigV3:
    """Configurazione per il disegno v3 (vedi RQ4 v3 in cima al modulo). Non
    riusa CampaignConfig di config.py: quella e' condivisa con pipeline_core.py
    (v1/v2), non va toccata, e non ha i campi n_w/arms di questo disegno."""
    num_clients: int = 3
    profile_cycle: tuple = ("unbalanced_v1", "random", "unbalanced_v2", "uniform")
    n_reps: int = 30
    n_eval: int = 200
    n_w: int = 200
    n_label: int = 50
    arms: tuple = ARMS
    finetune_learning_rate: float = 1e-4
    finetune_epochs: int = 3
    finetune_batch_size: int = 16
    global_test_size: int = 1000
    min_test_accuracy: float = 0.30
    min_per_class_accuracy: float = 0.05


class UnprotectedPropertyError(RuntimeError):
    """Una proprieta' che il disegno v3 deve garantire per costruzione non
    vale piu' — mai da ignorare o convertire in warning."""


# ---------------------------------------------------------------------------
# Generatori indipendenti per ripetizione/braccio/strategie (R: "Generatori")
# ---------------------------------------------------------------------------
def _name_salt(name):
    """Intero deterministico da una stringa (nome del braccio, eventualmente
    con suffisso), indipendente dalla posizione del braccio in config.arms:
    aggiungere o riordinare bracci non cambia il seme degli altri."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def _arm_rng(rep_seed, arm):
    return np.random.RandomState((rep_seed + _name_salt(arm)) % (2**31 - 1))


def _strategy_rng_s1(rep_seed):
    """Generatore della Strategia 1, indipendente dal braccio (N6): la sua
    estrazione dipende solo dal seme della ripetizione, non da quale arm la
    chiama, e non dal generatore di Strategia 2 (altrimenti il consumo
    variabile di stato della Strategia 1 — dipende dal profilo stimato, che
    varia per arm — farebbe divergere la posizione di partenza di Strategia
    2 fra i bracci)."""
    return np.random.RandomState((rep_seed + _name_salt("strategy::s1")) % (2**31 - 1))


def _strategy_rng_s2(rep_seed):
    """Generatore della Strategia 2, indipendente dal braccio E da quello di
    Strategia 1 (N6): stesso seme in ogni ripetizione per A0/A1/A2, quindi
    lo stesso sotto-campione di EVAL viene estratto nei tre bracci — il
    confronto fra condizioni e' appaiato, e il costo di etichettatura
    dichiarato per la Strategia 2 resta 50 per nodo, non 150."""
    return np.random.RandomState((rep_seed + _name_salt("strategy::s2")) % (2**31 - 1))


def _weights_checksum(weights):
    h = hashlib.sha256()
    for w in weights:
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Campionamento EVAL/W (quota troncata, nessuna redistribuzione del resto)
# ---------------------------------------------------------------------------
def _sample_quota_true_label(candidate_idx, y_pool, total_size, percentages, rng):
    """Quota per classe = int(total_size*pct), troncamento puro (nessuna
    redistribuzione del resto): stessa procedura di build_custom_test_set
    (RQ1-RQ3). Ritorna indici GLOBALI (sotto-insieme di candidate_idx)."""
    y_candidate = y_pool[candidate_idx]
    quotas = {label: int(total_size * pct) for label, pct in percentages.items()}
    if sum(quotas.values()) != total_size:
        raise UnprotectedPropertyError(
            f"le quote per classe non sommano a total_size={total_size}: {quotas} "
            f"(profilo con percentuali che a questo total_size non danno quote intere)"
        )
    chosen = []
    for label, n in quotas.items():
        if n <= 0:
            continue
        idx_in_candidate = np.where(y_candidate == label)[0]
        if len(idx_in_candidate) < n:
            raise UnprotectedPropertyError(
                f"classe {label}: richiesti {n} esempi, disponibili {len(idx_in_candidate)} "
                f"nel pool candidato (dimensione {len(candidate_idx)})"
            )
        chosen_rel = rng.choice(idx_in_candidate, size=n, replace=False)
        chosen.append(candidate_idx[chosen_rel])
    global_idx = np.concatenate(chosen) if chosen else np.array([], dtype=int)
    rng.shuffle(global_idx)
    return global_idx


# ---------------------------------------------------------------------------
# Strategie 1/2/3, portate 1:1 da operational_samples/profiles_evaluation.py
# ---------------------------------------------------------------------------
def _sample_according_op(predicted, actual, total_size, label_percentages, rng):
    """Porting 1:1 di sample_according_op (RQ1-RQ3, operational_samples/
    profiles_evaluation.py:18-42): quota per classe = int(total_size*pct),
    troncamento puro (NON _sample_by_label: nessuna redistribuzione del
    resto), RAISE se una quota non e' soddisfacibile — mai un fallback
    silenzioso. label_percentages e' un array di lunghezza num_classes
    (indice = etichetta), non un dict: l'ordine di iterazione dell'originale
    (Series con indice ordinato dopo .sort_index()/.reindex()) e' l'ordine
    di classe crescente, riprodotto qui con enumerate().

    IMPORTANTE per la fedelta' dello stato del generatore: l'originale non
    salta le classi con quota 0 (chiama comunque np.random.choice(...,
    size=0) per ognuna, dopo il .reindex() a tutte le num_classes classi).
    Un np.random.choice(a, size=0) CONSUMA comunque stato dal generatore
    (verificato empiricamente: due chiamate successive con size=3 danno
    risultati diversi se precedute o no da chiamate size=0) — quindi qui
    NON si salta mai la chiamata, a differenza di _sample_quota_true_label
    (dove pero' nessun profilo ha mai una quota 0, quindi il salto li' e'
    ininfluente in pratica, solo qui farebbe divergere lo stream."""
    chosen_pred, chosen_actual = [], []
    for label, pct in enumerate(label_percentages):
        num_samples = int(total_size * pct)
        label_indices = np.where(predicted == label)[0]
        if len(label_indices) < num_samples:
            raise UnprotectedPropertyError(
                f"Strategia 1: classe {label}, richiesti {num_samples}, "
                f"disponibili {len(label_indices)}"
            )
        chosen_indices = rng.choice(label_indices, size=num_samples, replace=False)
        if num_samples > 0:
            chosen_pred.append(predicted[chosen_indices])
            chosen_actual.append(actual[chosen_indices])
    if not chosen_pred:
        return np.array([], dtype=predicted.dtype), np.array([], dtype=actual.dtype)
    pred_final = np.concatenate(chosen_pred)
    actual_final = np.concatenate(chosen_actual)
    order = np.arange(len(pred_final))
    rng.shuffle(order)
    return pred_final[order], actual_final[order]


def _per_class_accuracy_vector(actual, predicted, num_classes):
    """Vettore di accuratezza per classe (indice 0..num_classes-1). 0.0 per
    le classi assenti da `actual`: nella formula pesata di Strategia 2/3
    coincide col comportamento di pandas Series.sum(skipna=True)
    dell'originale (il peso di una classe assente e' comunque 0, quindi il
    contributo e' 0 in entrambi i casi)."""
    out = np.zeros(num_classes)
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    for c in range(num_classes):
        mask = actual == c
        n = int(mask.sum())
        if n > 0:
            out[c] = float((predicted[mask] == c).mean())
    return out


def _compute_strategies(pred_eval, y_eval, per_class_acc_test_before,
                         per_class_acc_test_after, num_classes, rng_s1, rng_s2):
    """Strategie 1/2/3 su EVAL (mai su W), per la condizione (modello) i cui
    pred_eval sono passati. rng_s1/rng_s2 sono indipendenti dal braccio (N6):
    a parita' di ripetizione, rng_s2 e' seminato identico per A0/A1/A2, quindi
    idx2 (il sotto-campione di Strategia 2) e' lo stesso nei tre bracci — solo
    le predizioni valutate su quel sotto-campione cambiano con l'arm. Ritorna
    (est_s1, est_s2, est_s3, est_s3_refreshed, n_s1, n_s2, idx2)."""
    estimated_profile_eval = _class_distribution(pred_eval, num_classes)

    # Strategia 1: campiona STRATEGY_SAMPLE_SIZE per etichetta PREDETTA,
    # quote dal profilo predetto su EVAL; n_s1 puo' essere <50 per
    # troncamento (le percentuali qui non sono scelte per dare interi).
    s1_pred, s1_actual = _sample_according_op(
        pred_eval, y_eval, STRATEGY_SAMPLE_SIZE, estimated_profile_eval, rng_s1
    )
    n_s1 = len(s1_pred)
    est_s1 = float(accuracy_score(s1_actual, s1_pred)) if n_s1 > 0 else float("nan")

    # Strategia 2: campione uniforme di STRATEGY_SAMPLE_SIZE, pesato per il
    # profilo VERO dello stesso campione e l'accuratezza per classe misurata
    # sullo stesso campione. n_s2 = len(idx2), non la costante (N3): identico
    # a STRATEGY_SAMPLE_SIZE oggi (nessun troncamento in un campione
    # uniforme), ma registrato come quantita' effettiva, non presunta.
    idx2 = rng_s2.choice(len(y_eval), size=STRATEGY_SAMPLE_SIZE, replace=False)
    n_s2 = len(idx2)
    s2_pred = pred_eval[idx2]
    s2_actual = y_eval[idx2]
    profile_2 = _class_distribution(s2_actual, num_classes)
    per_class_acc_2 = _per_class_accuracy_vector(s2_actual, s2_pred, num_classes)
    est_s2 = float(np.dot(profile_2, per_class_acc_2))

    # Strategia 3: nessun campionamento aggiuntivo, usa tutto EVAL; due
    # varianti secondo quale set di accuratezze-per-classe-su-test si usa.
    est_s3 = float(np.dot(estimated_profile_eval, per_class_acc_test_before))
    est_s3_refreshed = float(np.dot(estimated_profile_eval, per_class_acc_test_after))

    return est_s1, est_s2, est_s3, est_s3_refreshed, n_s1, n_s2, idx2


# ---------------------------------------------------------------------------
# Verifica contro gli artefatti di RQ1-RQ3 (R10)
# ---------------------------------------------------------------------------
def _verify_against_rq1rq3_artifacts(y_test, pred_test_before, y_oper, predicted_oper_before):
    """Confronta il modello base e il pool caricati da questa pipeline con
    test_set.csv/operational_set.csv prodotti da export_test_operational.py
    nella STESSA cartella (stesso train_test_split, stesso random_state=42,
    stesso load_data_test()): se divergono, pesi o pool non sono quelli che
    RQ1-RQ3 hanno usato per questo seed. RAISE, non un confronto silenzioso."""
    import os
    if not os.path.exists("test_set.csv") or not os.path.exists("operational_set.csv"):
        raise UnprotectedPropertyError(
            "test_set.csv/operational_set.csv non trovati in questa cartella: "
            "impossibile verificare l'allineamento con RQ1-RQ3 (export_test_operational.py "
            "non e' mai stato eseguito qui)"
        )
    df_test = pd.read_csv("test_set.csv")
    if len(df_test) != len(y_test):
        raise UnprotectedPropertyError(
            f"test_set.csv ha {len(df_test)} righe, il test set di questa pipeline ne ha {len(y_test)}"
        )
    if not np.array_equal(df_test["actual"].to_numpy().astype(int), np.asarray(y_test).astype(int)):
        raise UnprotectedPropertyError("test_set.csv: 'actual' non coincide con y_test di questa pipeline")
    if not np.array_equal(df_test["predicted"].to_numpy().astype(int), np.asarray(pred_test_before).astype(int)):
        raise UnprotectedPropertyError(
            "test_set.csv: 'predicted' non coincide con le predizioni del modello base di questa pipeline "
            "(pesi round5 diversi da quelli usati da RQ1-RQ3?)"
        )

    df_oper = pd.read_csv("operational_set.csv")
    if len(df_oper) != len(y_oper):
        raise UnprotectedPropertyError(
            f"operational_set.csv ha {len(df_oper)} righe, il pool di questa pipeline ne ha {len(y_oper)}"
        )
    if not np.array_equal(df_oper["actual"].to_numpy().astype(int), np.asarray(y_oper).astype(int)):
        raise UnprotectedPropertyError("operational_set.csv: 'actual' non coincide con y_oper di questa pipeline")
    if not np.array_equal(df_oper["predicted"].to_numpy().astype(int), np.asarray(predicted_oper_before).astype(int)):
        raise UnprotectedPropertyError(
            "operational_set.csv: 'predicted' non coincide con le predizioni del modello base di questa pipeline"
        )


# ---------------------------------------------------------------------------
# Campagna per un singolo (dataset, seed)
# ---------------------------------------------------------------------------
def run_seed_campaign_v3(spec, seed, config, log=_log_flush, margins=None):
    """margins: se passata una lista, viene riempita con un record per
    (profile, client_id, rep) contenente il numero di esempi rimasti nel
    pool operazionale, per classe, DOPO aver rimosso sia EVAL che W —
    diagnostica per verificare quanto sono tirate le quote sui dataset con
    classi rare. Non altera il campionamento reale (osservazione pura)."""
    if config.num_clients != 3:
        raise UnprotectedPropertyError(
            f"num_clients={config.num_clients}: il disegno v3 e' verificato solo per num_clients=3 "
            f"(profile_cycle copre 3 dei 4 profili, 'uniform' escluso). "
            f"Non estendere a 6/12 senza rivedere il disegno."
        )

    workdir = str(spec.seed_dir(seed))
    rows = []
    with _workdir(workdir):
        module = _fresh_import_task(spec, seed)
        base_weights = _load_round5_weights(workdir)
        base_model = _build_model(module, spec, base_weights)
        base_model_checksum_start = _weights_checksum(base_model.get_weights())
        base_weights_checksum_start = _weights_checksum(base_weights)

        x_full, y_full = module.load_data_test()
        x_test, x_oper, y_test, y_oper = train_test_split(
            x_full, y_full, train_size=config.global_test_size, random_state=42
        )
        x_test = _to_array(x_test)
        y_test = np.asarray(y_test)
        x_oper = _to_array(x_oper)
        y_oper = np.asarray(y_oper)

        # --- sanity-check sul modello di partenza (identico a pipeline_core.py) ---
        pred_test_before = _predict_labels(base_model, x_test, spec)
        test_acc_before = float(accuracy_score(y_test, pred_test_before))
        per_class_before_vec = _per_class_accuracy_vector(y_test, pred_test_before, spec.num_classes)
        support_before = np.array([int((y_test == c).sum()) for c in range(spec.num_classes)])
        min_per_class = float(per_class_before_vec[support_before > 0].min()) if (support_before > 0).any() else 0.0
        if test_acc_before < config.min_test_accuracy or min_per_class < config.min_per_class_accuracy:
            log(f"[{spec.name} seed={seed}] STOP: modello round5 degenere "
                f"(test_acc={test_acc_before:.4f}, min_per_class={min_per_class:.4f}) — "
                f"nessuna riga prodotta per questo seed.")
            raise DegenerateModelError(spec.name, seed, test_acc_before, min_per_class)
        log(f"[{spec.name} seed={seed}] sanity-check OK (test_acc={test_acc_before:.4f}, "
            f"min_per_class={min_per_class:.4f})")

        predicted_oper_before = _predict_labels(base_model, x_oper, spec)

        # R10: allineamento coi pesi/pool usati da RQ1-RQ3 per questo stesso seed.
        _verify_against_rq1rq3_artifacts(y_test, pred_test_before, y_oper, predicted_oper_before)

        full_pool_idx = np.arange(len(y_oper))

        for client_id in range(config.num_clients):
            profile_name = config.profile_cycle[client_id % len(config.profile_cycle)]
            percentages = spec.profiles[profile_name]

            x_train, y_train, _, _ = module.load_data(client_id, config.num_clients)
            train_dist = _class_distribution(np.asarray(y_train), spec.num_classes)

            for rep in range(config.n_reps):
                rep_seed = (seed * 1_000_003 + client_id * 9_973 + rep) % (2**31 - 1)
                rng_evalw = np.random.RandomState(rep_seed)

                # 1. EVAL: 200 dal pool operazionale, profilo VERO, per primo.
                eval_idx = _sample_quota_true_label(
                    full_pool_idx, y_oper, config.n_eval, percentages, rng_evalw
                )
                # 2. W: 200 dal pool meno EVAL, profilo VERO.
                remaining_after_eval = np.setdiff1d(full_pool_idx, eval_idx, assume_unique=True)
                w_idx = _sample_quota_true_label(
                    remaining_after_eval, y_oper, config.n_w, percentages, rng_evalw
                )

                if len(eval_idx) != config.n_eval:
                    raise UnprotectedPropertyError(f"EVAL: {len(eval_idx)} esempi, attesi {config.n_eval}")
                if len(w_idx) != config.n_w:
                    raise UnprotectedPropertyError(f"W: {len(w_idx)} esempi, attesi {config.n_w}")
                if not set(eval_idx.tolist()).isdisjoint(set(w_idx.tolist())):
                    raise UnprotectedPropertyError("W ed EVAL non disgiunti")

                # Proprieta' non protetta: conteggi per classe di EVAL e W
                # devono coincidere ESATTAMENTE con le quote del profilo VERO.
                expected_quota = {lab: int(config.n_eval * pct) for lab, pct in percentages.items()}
                counts_eval = np.bincount(y_oper[eval_idx].astype(int), minlength=spec.num_classes)
                counts_w = np.bincount(y_oper[w_idx].astype(int), minlength=spec.num_classes)
                for lab, n in expected_quota.items():
                    if counts_eval[lab] != n:
                        raise UnprotectedPropertyError(
                            f"EVAL classe {lab}: {counts_eval[lab]} esempi, attesi {n} dalla quota del profilo vero"
                        )
                    if counts_w[lab] != n:
                        raise UnprotectedPropertyError(
                            f"W classe {lab}: {counts_w[lab]} esempi, attesi {n} dalla quota del profilo vero"
                        )

                if margins is not None:
                    remaining_after_w = np.setdiff1d(remaining_after_eval, w_idx, assume_unique=True)
                    counts = np.bincount(y_oper[remaining_after_w].astype(int), minlength=spec.num_classes)
                    margins.append({
                        "profile": profile_name, "client_id": client_id, "rep": rep,
                        **{f"class_{c}": int(counts[c]) for c in range(spec.num_classes)},
                    })

                y_eval = y_oper[eval_idx]
                pred_eval_before = predicted_oper_before[eval_idx]
                true_acc_before = float(accuracy_score(y_eval, pred_eval_before))

                y_w = y_oper[w_idx]
                pred_w = predicted_oper_before[w_idx]

                # Profilo stimato: Metodo I sulle predette di W (non di EVAL) —
                # usato per la quota di A1 e per profile_deviation_from_train.
                estimated_profile = _class_distribution(pred_w, spec.num_classes)
                profile_deviation_from_train = _euclidean(estimated_profile, train_dist)
                estimated_profile_json = json.dumps(
                    {int(k): round(float(v), 6) for k, v in enumerate(estimated_profile)}
                )
                train_class_dist_json = json.dumps(
                    {int(k): round(float(v), 6) for k, v in enumerate(train_dist)}
                )

                idx2_reference = None  # per N6: verifica che Strategia 2 estragga lo stesso sotto-campione in A0/A1/A2
                for arm in config.arms:
                    rng_arm = _arm_rng(rep_seed, arm)
                    # N6: generatori delle Strategie indipendenti dal braccio
                    # (stesso seme per A0/A1/A2 in questa ripetizione).
                    rng_s1 = _strategy_rng_s1(rep_seed)
                    rng_s2 = _strategy_rng_s2(rep_seed)

                    label_idx = np.array([], dtype=int)
                    if arm == "A1":
                        percentages_est = pd.Series(pred_w).value_counts(normalize=True).to_dict()
                        _, _, rel_idx = _sample_by_label(
                            x_oper[w_idx], pred_w, y_w, config.n_label, percentages_est, rng_arm,
                        )
                        label_idx = w_idx[rel_idx]

                        # Proprieta' non protetta: conteggi per etichetta
                        # PREDETTA di A1 devono coincidere con le quote del
                        # profilo stimato (stessa redistribuzione del resto
                        # di _sample_by_label, ricalcolata qui per verifica).
                        quotas_a1 = {lab: int(config.n_label * pct) for lab, pct in percentages_est.items()}
                        remainder = config.n_label - sum(quotas_a1.values())
                        if remainder > 0 and quotas_a1:
                            top_label = max(quotas_a1, key=lambda lab: percentages_est[lab])
                            quotas_a1[top_label] += remainder
                        pred_label_idx = predicted_oper_before[label_idx]
                        counts_a1 = pd.Series(pred_label_idx).value_counts().to_dict()
                        for lab, n in quotas_a1.items():
                            if counts_a1.get(lab, 0) != n:
                                raise UnprotectedPropertyError(
                                    f"A1 classe predetta {lab}: {counts_a1.get(lab, 0)} esempi, "
                                    f"attesi {n} dalla quota del profilo stimato"
                                )
                    elif arm == "A2":
                        rel_idx = rng_arm.choice(np.arange(len(w_idx)), size=config.n_label, replace=False)
                        label_idx = w_idx[rel_idx]

                    if arm != "A0":
                        if len(label_idx) != config.n_label:
                            raise UnprotectedPropertyError(
                                f"{arm}: attesi {config.n_label} esempi, ottenuti {len(label_idx)}"
                            )
                        if not set(label_idx.tolist()).issubset(set(w_idx.tolist())):
                            raise UnprotectedPropertyError(f"{arm}: esempi selezionati non contenuti in W")
                        if not set(label_idx.tolist()).isdisjoint(set(eval_idx.tolist())):
                            raise UnprotectedPropertyError(f"{arm}: esempi selezionati non disgiunti da EVAL")

                    n_label = len(label_idx)
                    if n_label > 0:
                        counts_label = np.bincount(y_oper[label_idx].astype(int), minlength=spec.num_classes)
                        label_class_dist = json.dumps({int(k): int(v) for k, v in enumerate(counts_label)})
                    else:
                        label_class_dist = None

                    if arm == "A0":
                        model_ft = base_model
                    else:
                        x_label = x_oper[label_idx]
                        y_label = y_oper[label_idx]
                        model_ft = _clone_model_with_weights(module, spec, base_weights, config.finetune_learning_rate)
                        model_ft.fit(
                            x_label, y_label,
                            epochs=config.finetune_epochs,
                            batch_size=config.finetune_batch_size,
                            verbose=0,
                            shuffle=True,
                        )

                    pred_eval_after = _predict_labels(model_ft, x_oper[eval_idx], spec)
                    true_acc_after = float(accuracy_score(y_eval, pred_eval_after))

                    pred_test_after = _predict_labels(model_ft, x_test, spec)
                    test_acc_after = float(accuracy_score(y_test, pred_test_after))
                    per_class_after_vec = _per_class_accuracy_vector(y_test, pred_test_after, spec.num_classes)

                    # D1-D3: stime delle Strategie 1/2/3 su EVAL, per la
                    # condizione (modello) di QUESTO braccio.
                    est_s1, est_s2, est_s3, est_s3_refreshed, n_s1, n_s2, idx2 = _compute_strategies(
                        pred_eval_after, y_eval, per_class_before_vec, per_class_after_vec,
                        spec.num_classes, rng_s1, rng_s2,
                    )

                    # N6: verifica che Strategia 2 estragga lo stesso
                    # sotto-campione di EVAL in A0/A1/A2 di questa ripetizione.
                    if idx2_reference is None:
                        idx2_reference = idx2
                    elif not np.array_equal(idx2, idx2_reference):
                        raise UnprotectedPropertyError(
                            f"Strategia 2: indici diversi fra bracci nella stessa ripetizione "
                            f"(client={client_id}, rep={rep}, arm={arm})"
                        )

                    rows.append({
                        "dataset": spec.name, "seed": seed, "num_clients": config.num_clients,
                        "client_id": client_id, "profile": profile_name, "arm": arm, "rep": rep,
                        "n_label": n_label, "n_eval": len(y_eval), "n_w": len(y_w),
                        "label_class_dist": label_class_dist,
                        "estimated_profile": estimated_profile_json,
                        "train_class_dist": train_class_dist_json,
                        "true_acc_before": true_acc_before, "true_acc_after": true_acc_after,
                        "true_acc_diff": true_acc_after - true_acc_before,
                        "test_acc_before": test_acc_before, "test_acc_after": test_acc_after,
                        "test_acc_diff": test_acc_after - test_acc_before,
                        "profile_deviation_from_train": profile_deviation_from_train,
                        "est_s1": est_s1, "est_s2": est_s2, "est_s3": est_s3, "est_s3_refreshed": est_s3_refreshed,
                        "err_s1": (est_s1 - true_acc_after) if n_s1 > 0 else float("nan"),
                        "err_s2": est_s2 - true_acc_after,
                        "err_s3": est_s3 - true_acc_after,
                        "err_s3_refreshed": est_s3_refreshed - true_acc_after,
                        "n_s1": n_s1, "n_s2": n_s2,
                        "finetune_lr": config.finetune_learning_rate,
                        "finetune_epochs": config.finetune_epochs,
                        "finetune_batch_size": config.finetune_batch_size,
                    })
                    if len(rows) == 1 and tuple(rows[0].keys()) != ROW_COLUMNS:
                        raise UnprotectedPropertyError(
                            f"ROW_COLUMNS non e' allineato alle chiavi effettive della riga: "
                            f"atteso {ROW_COLUMNS}, ottenuto {tuple(rows[0].keys())} "
                            f"(aggiorna la costante dopo aver cambiato rows.append)"
                        )
        base_model_checksum_end = _weights_checksum(base_model.get_weights())
        if base_model_checksum_end != base_model_checksum_start:
            raise UnprotectedPropertyError(
                f"[{spec.name} seed={seed}] i pesi del modello base/A0 sono cambiati durante il seed "
                f"({base_model_checksum_start} -> {base_model_checksum_end})"
            )
        # N5: checksum anche sulla lista numpy base_weights (non solo sul
        # modello che la incapsula): _clone_model_with_weights la legge per
        # ogni braccio/ripetizione diverso da A0, quindi una mutazione in
        # place qui corromperebbe TUTTI i cloni successivi in silenzio.
        base_weights_checksum_end = _weights_checksum(base_weights)
        if base_weights_checksum_end != base_weights_checksum_start:
            raise UnprotectedPropertyError(
                f"[{spec.name} seed={seed}] base_weights e' cambiata durante il seed "
                f"({base_weights_checksum_start} -> {base_weights_checksum_end})"
            )
        log(f"[{spec.name} seed={seed}] completato: {len(rows)} righe")
    return rows


# run_full_campaign_v3 (esecuzione monolitica, non ripartibile) e' stata
# rimossa: run_campaign_v3.py usa run_with_resume (R4), che scrive una parte
# verificata per (dataset, seed) e permette la ripresa. run_seed_campaign_v3
# resta il punto d'ingresso per un singolo (dataset, seed) — usato anche da
# smoke_test_v3.py e smoke_test_v3_margins.py.
