"""
Motore generico della campagna di fine-tuning locale sui dati operazionali
etichettati. Un solo modulo per TUTTI i dataset: la parte specifica per
dataset e' isolata in dataset_specs.py (path, percentuali di profilo, numero
di classi, output binario o softmax). Nessuno script esistente viene
modificato: task.py di ciascun dataset viene importato dinamicamente e
invocato cosi' com'e' (load_model/load_data/load_data_test).

Disegno delle misure per (dataset, seed, client, rep):
  - EVAL (n_eval=150 di default) e' campionato dal pool operazionale globale
    secondo il profilo VERO assegnato al client: e' lo stream "reale" che il
    client osserverebbe in produzione, usato per misurare l'accuratezza vera
    prima/dopo il fine-tuning ed e' IDENTICO per i tre bracci nella stessa
    ripetizione (confronto equo).
  - Il profilo stimato (Metodo I) e' calcolato dalle etichette PREDETTE sul
    set EVAL (cio' che il client osserva), non su un campione separato.
  - LABEL (n_label=50) e' disgiunto da EVAL per costruzione (campionato dal
    pool operazionale ESCLUSI gli indici di EVAL) e viene ricampionato in modo
    diverso per ciascun braccio:
      A0: nessun campione, nessun fine-tuning.
      A1: campionato per matchare il profilo STIMATO (Metodo I) qui sopra.
      A2: campionato uniformemente a caso, nessun vincolo di profilo.
  - Le Strategie 1/2/3 (stessa formula di profiles_evaluation.py) sono
    ricalcolate sul modello fine-tuned usando EVAL come campione osservato,
    e confrontate con la vera accuratezza post-fine-tuning sullo stesso EVAL.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

_EVICT_MODULES = ["task", "config", "text_cleaning"]


class DegenerateModelError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Import dinamico di task.py nella working dir corretta per il seed dato
# --------------------------------------------------------------------------
@contextmanager
def _workdir(path):
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    os.chdir(path)
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


def _fresh_import_task(spec, seed):
    """Reimporta task.py da zero (env RUN_SEED impostato PRIMA dell'import,
    esattamente come nei run originali lanciati come processi separati per
    seed) cosi' che il partizionamento client (IidPartitioner) e ogni altra
    inizializzazione seed-dipendente a livello di modulo siano IDENTICI a
    quelli usati per produrre i pesi round5 caricati subito dopo."""
    os.environ["RUN_SEED"] = str(seed)
    for name in _EVICT_MODULES:
        sys.modules.pop(name, None)
    spec_obj = importlib.util.spec_from_file_location("task", str(spec.task_file))
    module = importlib.util.module_from_spec(spec_obj)
    sys.modules["task"] = module
    spec_obj.loader.exec_module(module)
    return module


def _load_round5_weights(workdir):
    weight_dir = os.path.join(workdir, "saved_model", "round5")
    files = sorted(os.listdir(weight_dir), key=lambda f: int(f.split("_")[1].split(".")[0]))
    return [np.load(os.path.join(weight_dir, f)) for f in files]


def _build_model(module, spec, weights):
    model = module.load_model()
    try:
        model.set_weights(weights)
    except ValueError:
        # Sequential con Embedding come primo layer: non e' "built" finche'
        # non gli si specifica esplicitamente l'input shape.
        max_len = getattr(module, "MAX_LEN")
        model.build(input_shape=(None, max_len))
        model.set_weights(weights)
    return model


def _clone_model_with_weights(module, spec, base_weights, lr):
    """Copia fresca del modello di partenza (round5), ricompilata con il
    learning rate di fine-tuning. Una copia per braccio/ripetizione, cosi'
    il fine-tuning di un braccio non inquina gli altri."""
    model = module.load_model()
    try:
        model.set_weights(base_weights)
    except ValueError:
        max_len = getattr(module, "MAX_LEN")
        model.build(input_shape=(None, max_len))
        model.set_weights(base_weights)
    loss = model.loss
    optimizer = __import__("keras").optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model


def _to_array(x):
    """Converte in ndarray numerico. Necessario per Covertype: load_data_test
    restituisce un DataFrame con colonne miste float64/bool che np.asarray
    trasformerebbe in dtype=object (Keras rifiuta object)."""
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=np.float32)
    return np.asarray(x)


def _predict_labels(model, x, spec):
    raw = model.predict(_to_array(x), verbose=0)
    if spec.is_binary:
        return (raw.reshape(-1) > 0.5).astype(int)
    return np.argmax(raw, axis=1)


def _class_distribution(labels, num_classes):
    counts = np.bincount(np.asarray(labels).astype(int), minlength=num_classes).astype(float)
    total = counts.sum()
    return counts / total if total > 0 else counts


def _euclidean(p, q):
    return float(np.linalg.norm(np.asarray(p) - np.asarray(q)))


def _sample_by_label(x, y_selector, y_payload, total_size, percentages, rng):
    """Equivalente di build_custom_test_set / sample_according_op: pesca
    total_size*pct esempi per ciascuna classe scegliendo fra gli indici dove
    y_selector == classe (senza reinserimento), poi mescola. Ritorna
    (x_sel, y_payload_sel, indices_sel) cosi' il chiamante puo' escludere
    questi indici da pool successivi (assert di disgiunzione)."""
    y_selector = np.asarray(y_selector)
    # Quota per classe: troncamento (come l'originale build_custom_test_set),
    # con il resto assegnato alla classe di percentuale piu' alta cosi' che
    # la somma sia SEMPRE esattamente total_size (n_eval/n_label esatti,
    # non "circa" — richiesto esplicitamente dalla verifica sul numero di
    # righe/esempi attesi).
    labels = list(percentages.keys())
    quotas = {lab: int(total_size * percentages[lab]) for lab in labels}
    remainder = total_size - sum(quotas.values())
    if remainder > 0:
        top_label = max(labels, key=lambda lab: percentages[lab])
        quotas[top_label] += remainder
    chosen = []
    for label, n in quotas.items():
        if n <= 0:
            continue
        idx = np.where(y_selector == label)[0]
        if len(idx) < n:
            raise ValueError(f"classe {label}: richiesti {n}, disponibili {len(idx)}")
        chosen.append(rng.choice(idx, size=n, replace=False))
    indices = np.concatenate(chosen) if chosen else np.array([], dtype=int)
    rng.shuffle(indices)
    x_arr = np.asarray(x)
    return x_arr[indices], np.asarray(y_payload)[indices], indices


def _sample_uniform(x, y, total_size, rng, exclude_idx=None):
    n_total = len(y)
    pool = np.arange(n_total)
    if exclude_idx is not None and len(exclude_idx) > 0:
        pool = np.setdiff1d(pool, exclude_idx, assume_unique=False)
    indices = rng.choice(pool, size=total_size, replace=False)
    x_arr = np.asarray(x)
    return x_arr[indices], np.asarray(y)[indices], indices


def _strategy_1(x_eval, y_eval, predicted_eval, n_sub, rng):
    """Metodo I: profilo stimato dalle etichette PREDETTE sull'osservato,
    ricampiona n_sub esempi che matchano quel profilo, stima l'accuratezza
    come frazione corretta sul sotto-campione."""
    num_classes_seen = np.unique(predicted_eval)
    counts = pd.Series(predicted_eval).value_counts(normalize=True)
    percentages = counts.to_dict()
    try:
        _, _, idx = _sample_by_label(x_eval, predicted_eval, y_eval, n_sub, percentages, rng)
    except ValueError:
        # profilo stimato troppo sbilanciato per il budget richiesto entro
        # l'insieme osservato: usa quanti esempi per classe sono disponibili,
        # scalando la percentuale al budget effettivamente soddisfacibile.
        idx = rng.choice(np.arange(len(y_eval)), size=min(n_sub, len(y_eval)), replace=False)
    sampled_actual = np.asarray(y_eval)[idx]
    sampled_pred = np.asarray(predicted_eval)[idx]
    return float(accuracy_score(sampled_actual, sampled_pred))


def _strategy_2(x_eval, y_eval, predicted_eval, n_sub, rng):
    """Metodo II: campione casuale, media dell'accuratezza per-classe pesata
    dalla distribuzione (sulle etichette VERE) dello stesso campione."""
    idx = rng.choice(np.arange(len(y_eval)), size=min(n_sub, len(y_eval)), replace=False)
    sub_actual = np.asarray(y_eval)[idx]
    sub_pred = np.asarray(predicted_eval)[idx]
    df = pd.DataFrame({"actual": sub_actual, "predicted": sub_pred})
    profile = df["actual"].value_counts(normalize=True)
    per_class_acc = df.groupby("actual").apply(lambda g: (g["actual"] == g["predicted"]).mean())
    return float((profile * per_class_acc).reindex(profile.index).sum())


def _strategy_3(predicted_eval, y_eval, per_class_acc_test):
    """Metodo III: profilo stimato dalle etichette predette su TUTTO
    l'osservato, pesato per l'accuratezza per-classe misurata sul test set
    globale (nessun ricampionamento aggiuntivo, nessun costo di
    etichettatura)."""
    profile = pd.Series(predicted_eval).value_counts(normalize=True)
    weights = profile.reindex(per_class_acc_test.index).fillna(0.0)
    return float((weights * per_class_acc_test.reindex(weights.index).fillna(0.0)).sum())


# --------------------------------------------------------------------------
# Campagna per un singolo (dataset, seed)
# --------------------------------------------------------------------------
def run_seed_campaign(spec, seed, config, log=print):
    workdir = str(spec.seed_dir(seed))
    rows = []
    with _workdir(workdir):
        module = _fresh_import_task(spec, seed)
        base_weights = _load_round5_weights(workdir)
        base_model = _build_model(module, spec, base_weights)

        x_full, y_full = module.load_data_test()
        x_test, x_oper, y_test, y_oper = train_test_split(
            x_full, y_full, train_size=config.global_test_size, random_state=42
        )
        x_test = _to_array(x_test)
        y_test = np.asarray(y_test)
        x_oper = _to_array(x_oper)
        y_oper = np.asarray(y_oper)

        # --- W3-like: controllo di sanita' sul modello di partenza ---------
        pred_test_before = _predict_labels(base_model, x_test, spec)
        test_acc_before = float(accuracy_score(y_test, pred_test_before))
        per_class_before = (
            pd.DataFrame({"actual": y_test, "predicted": pred_test_before})
            .groupby("actual").apply(lambda g: (g["actual"] == g["predicted"]).mean())
        )
        min_per_class = float(per_class_before.min()) if len(per_class_before) else 0.0
        if test_acc_before < config.min_test_accuracy or min_per_class < config.min_per_class_accuracy:
            log(f"[{spec.name} seed={seed}] STOP: modello round5 degenere "
                f"(test_acc={test_acc_before:.4f}, min_per_class={min_per_class:.4f}) — "
                f"nessuna riga prodotta per questo seed.")
            raise DegenerateModelError(spec.name, seed, test_acc_before, min_per_class)
        log(f"[{spec.name} seed={seed}] sanity-check OK (test_acc={test_acc_before:.4f}, "
            f"min_per_class={min_per_class:.4f})")

        predicted_oper_before = _predict_labels(base_model, x_oper, spec)

        for client_id in range(config.num_clients):
            profile_name = config.profile_cycle[client_id % len(config.profile_cycle)]
            percentages = spec.profiles[profile_name]

            x_train, y_train, _, _ = module.load_data(client_id, config.num_clients)
            train_dist = _class_distribution(np.asarray(y_train), spec.num_classes)

            for rep in range(config.n_reps):
                rep_seed = (seed * 1_000_003 + client_id * 9_973 + rep) % (2**31 - 1)
                rng = np.random.RandomState(rep_seed)

                x_eval, y_eval, eval_idx = _sample_by_label(
                    x_oper, y_oper, y_oper, config.n_eval, percentages, rng
                )
                pred_eval_idx = predicted_oper_before[eval_idx]

                true_acc_before = float(accuracy_score(y_eval, pred_eval_idx))
                estimated_profile = _class_distribution(pred_eval_idx, spec.num_classes)
                deviation_ed = _euclidean(estimated_profile, train_dist)

                remaining_pool = np.setdiff1d(np.arange(len(y_oper)), eval_idx, assume_unique=True)

                for arm in config.arms:
                    n_label = 0
                    label_idx = np.array([], dtype=int)
                    if arm == "A1":
                        percentages_est = pd.Series(pred_eval_idx).value_counts(normalize=True).to_dict()
                        try:
                            _, _, rel_idx = _sample_by_label(
                                x_oper[remaining_pool], predicted_oper_before[remaining_pool],
                                y_oper[remaining_pool], config.n_label, percentages_est, rng,
                            )
                            label_idx = remaining_pool[rel_idx]
                        except ValueError:
                            label_idx = rng.choice(remaining_pool, size=config.n_label, replace=False)
                        n_label = len(label_idx)
                    elif arm == "A2":
                        # Strategia 2 del paper: casuale FRA I DATI CHE IL NODO
                        # OSSERVA, cioe' dallo stream che segue il profilo VERO
                        # assegnato al nodo (le stesse percentuali di EVAL),
                        # non dal pool operazionale grezzo. Disgiunto da EVAL
                        # per costruzione (campionato da remaining_pool).
                        try:
                            _, _, rel_idx = _sample_by_label(
                                x_oper[remaining_pool], y_oper[remaining_pool],
                                y_oper[remaining_pool], config.n_label, percentages, rng,
                            )
                            label_idx = remaining_pool[rel_idx]
                        except ValueError:
                            label_idx = rng.choice(remaining_pool, size=config.n_label, replace=False)
                        n_label = len(label_idx)
                    elif arm == "A_natural_pool_random":
                        # Baseline diversa (non la Strategia 2): casuale dal
                        # pool operazionale GREZZO, senza vincolo di profilo —
                        # cioe' la distribuzione naturale del pool, non quella
                        # del nodo. Utile come confronto profilo-vs-naturale,
                        # una domanda legittima ma diversa da A2.
                        label_idx = rng.choice(remaining_pool, size=config.n_label, replace=False)
                        n_label = len(label_idx)

                    assert set(label_idx.tolist()).isdisjoint(set(eval_idx.tolist())), \
                        "insieme di etichettatura ed insieme di misura non disgiunti"

                    if n_label > 0:
                        label_class_dist = json.dumps(
                            {int(k): round(float(v), 4) for k, v in
                             enumerate(_class_distribution(y_oper[label_idx], spec.num_classes))}
                        )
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

                    pred_eval_after = _predict_labels(model_ft, x_eval, spec)
                    true_acc_after = float(accuracy_score(y_eval, pred_eval_after))

                    pred_test_after = _predict_labels(model_ft, x_test, spec)
                    test_acc_after = float(accuracy_score(y_test, pred_test_after))
                    per_class_after = (
                        pd.DataFrame({"actual": y_test, "predicted": pred_test_after})
                        .groupby("actual").apply(lambda g: (g["actual"] == g["predicted"]).mean())
                    )

                    n_sub = min(50, config.n_eval)
                    acc_1 = _strategy_1(x_eval, y_eval, pred_eval_after, n_sub, rng)
                    acc_2 = _strategy_2(x_eval, y_eval, pred_eval_after, n_sub, rng)
                    acc_3 = _strategy_3(pred_eval_after, y_eval, per_class_after)

                    rows.append({
                        "dataset": spec.name, "seed": seed, "num_clients": config.num_clients,
                        "client_id": client_id, "profile": profile_name, "arm": arm, "rep": rep,
                        "n_label": n_label, "n_eval": len(y_eval),
                        "label_class_dist": label_class_dist,
                        "true_acc_before": true_acc_before, "true_acc_after": true_acc_after,
                        "true_acc_diff": true_acc_after - true_acc_before,
                        "test_acc_before": test_acc_before, "test_acc_after": test_acc_after,
                        "test_acc_diff": test_acc_after - test_acc_before,
                        "deviation_ed": deviation_ed,
                        "acc_1_post": acc_1, "acc_2_post": acc_2, "acc_3_post": acc_3,
                        "err_1_post": abs(acc_1 - true_acc_after),
                        "err_2_post": abs(acc_2 - true_acc_after),
                        "err_3_post": abs(acc_3 - true_acc_after),
                        "finetune_lr": config.finetune_learning_rate,
                        "finetune_epochs": config.finetune_epochs,
                        "finetune_batch_size": config.finetune_batch_size,
                    })
        log(f"[{spec.name} seed={seed}] completato: {len(rows)} righe")
    return rows


def run_full_campaign(specs, seeds_by_dataset, config, out_csv, log=print):
    all_rows = []
    skipped = []
    t0 = time.time()
    for spec in specs:
        seeds = seeds_by_dataset.get(spec.name, spec.all_seeds())
        for seed in seeds:
            try:
                rows = run_seed_campaign(spec, seed, config, log=log)
                all_rows.extend(rows)
            except DegenerateModelError as e:
                skipped.append(str(e))
                continue
    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    log(f"Scritte {len(df)} righe in {out_csv} ({time.time()-t0:.0f}s). Seed saltati per sanity-check: {skipped}")
    return df
