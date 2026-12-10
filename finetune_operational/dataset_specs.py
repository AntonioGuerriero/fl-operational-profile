"""
Specifiche per dataset per la pipeline di fine-tuning locale su dati
operazionali etichettati (finetune_operational/pipeline_core.py).

Ogni DatasetSpec e' un adattatore SOTTILE verso il codice esistente (task.py
di ciascun dataset, non modificato): path del modulo, cartella di lavoro per
ciascun seed (dove vivono i pesi round5 e, per Covertype/testo, i file locali
che load_data()/load_model() si aspettano nella cwd), numero di classi, se
l'output e' sigmoid binario, e i dizionari di percentuale per i 4 profili
operazionali (uniform/random/unbalanced_v1/unbalanced_v2), copiati (non
importati) dagli script evaluate_after_training_csv.py originali di ciascun
dataset perche' quegli script non espongono le percentuali come funzione
riusabile.
"""
from dataclasses import dataclass, field
from pathlib import Path

from project_root import project_root

PROJECT_ROOT = project_root()


@dataclass
class DatasetSpec:
    name: str
    task_file: Path                 # path assoluto al task.py da importare (unico, non per-seed)
    base_dir: Path                  # cartella base del dataset (per seed 42 se non ha rerun_v2)
    seed42_dir: Path                # cartella con pesi/config/tokenizer per seed 42
    multiseed_dir: Path             # cartella rerun_multiseed/ (contiene seed_<N>/)
    excluded_seeds: tuple           # seed esclusi (es. Covertype: seed 3 degenere)
    num_classes: int
    is_binary: bool                 # True solo per Sentiment140 (sigmoid, non softmax)
    profiles: dict                  # {profile_name: {class_label: pct, ...}}

    def seed_dir(self, seed: int) -> Path:
        if seed == 42:
            return self.seed42_dir
        return self.multiseed_dir / f"seed_{seed}"

    def all_seeds(self):
        return [s for s in (42, 1, 2, 3, 4) if s not in self.excluded_seeds]


# --- CIFAR10 -----------------------------------------------------------
CIFAR10 = DatasetSpec(
    name="CIFAR10",
    task_file=PROJECT_ROOT / "experiments/test_cifar10/test/task.py",
    base_dir=PROJECT_ROOT / "experiments/test_cifar10",
    seed42_dir=PROJECT_ROOT / "experiments/test_cifar10/rerun_multiseed/seed_42",
    multiseed_dir=PROJECT_ROOT / "experiments/test_cifar10/rerun_multiseed",
    excluded_seeds=(),
    num_classes=10,
    is_binary=False,
    profiles={
        "uniform": {i: 0.1 for i in range(10)},
        "random": {0: .05, 1: .01, 2: .23, 3: .05, 4: .18, 5: .05, 6: .08, 7: .05, 8: .20, 9: .10},
        "unbalanced_v1": {**{i: 0.19 for i in range(5)}, **{i: 0.01 for i in range(5, 10)}},
        "unbalanced_v2": {**{i: 0.01 for i in range(5)}, **{i: 0.19 for i in range(5, 10)}},
    },
)

# --- FMNIST --------------------------------------------------------------
FMNIST = DatasetSpec(
    name="FMNIST",
    task_file=PROJECT_ROOT / "experiments/test_fmnist/test/task.py",
    base_dir=PROJECT_ROOT / "experiments/test_fmnist",
    seed42_dir=PROJECT_ROOT / "experiments/test_fmnist/rerun_multiseed/seed_42",
    multiseed_dir=PROJECT_ROOT / "experiments/test_fmnist/rerun_multiseed",
    excluded_seeds=(),
    num_classes=10,
    is_binary=False,
    profiles={
        "uniform": {i: 0.1 for i in range(10)},
        "random": {0: .05, 1: .01, 2: .23, 3: .05, 4: .18, 5: .05, 6: .08, 7: .05, 8: .20, 9: .10},
        "unbalanced_v1": {**{i: 0.19 for i in range(5)}, **{i: 0.01 for i in range(5, 10)}},
        "unbalanced_v2": {**{i: 0.01 for i in range(5)}, **{i: 0.19 for i in range(5, 10)}},
    },
)

# --- Covertype -------------------------------------------------------------
COVERTYPE = DatasetSpec(
    name="Covertype",
    task_file=PROJECT_ROOT / "experiments/tabular_covertype/test/task.py",
    base_dir=PROJECT_ROOT / "experiments/tabular_covertype",
    seed42_dir=PROJECT_ROOT / "experiments/tabular_covertype/rerun_v2",
    multiseed_dir=PROJECT_ROOT / "experiments/tabular_covertype/rerun_multiseed",
    excluded_seeds=(3,),  # training degenere, vedi sanity_check.json di seed_3
    num_classes=7,
    is_binary=False,
    profiles={
        "uniform": {0: .14, 1: .14, 2: .15, 3: .15, 4: .14, 5: .14, 6: .14},
        "random": {0: .21, 1: .11, 2: .18, 3: .09, 4: .15, 5: .08, 6: .18},
        "unbalanced_v1": {0: .25, 1: .24, 2: .24, 3: .24, 4: .01, 5: .01, 6: .01},
        "unbalanced_v2": {0: .01, 1: .01, 2: .01, 3: .24, 4: .24, 5: .24, 6: .25},
    },
)

# --- Financial Sentiment ----------------------------------------------------
FINANCIAL_SENTIMENT = DatasetSpec(
    name="FinancialSentiment",
    task_file=PROJECT_ROOT / "experiments/financial_sentiment/test/test/task.py",
    base_dir=PROJECT_ROOT / "experiments/financial_sentiment/test",
    seed42_dir=PROJECT_ROOT / "experiments/financial_sentiment/test/rerun_v2",
    multiseed_dir=PROJECT_ROOT / "experiments/financial_sentiment/test/rerun_multiseed",
    excluded_seeds=(),
    num_classes=3,
    is_binary=False,
    profiles={
        "uniform": {0: .33, 1: .33, 2: .34},
        "random": {0: .75, 1: .15, 2: .10},
        "unbalanced_v1": {0: .45, 1: .45, 2: .10},
        "unbalanced_v2": {0: .10, 1: .45, 2: .45},
    },
)

# --- Sentiment140 ------------------------------------------------------------
SENTIMENT140 = DatasetSpec(
    name="Sentiment140",
    task_file=PROJECT_ROOT / "experiments/sentiment/test/test/task.py",
    base_dir=PROJECT_ROOT / "experiments/sentiment/test",
    seed42_dir=PROJECT_ROOT / "experiments/sentiment/test/rerun_v2",
    multiseed_dir=PROJECT_ROOT / "experiments/sentiment/test/rerun_multiseed",
    excluded_seeds=(),
    num_classes=2,
    is_binary=True,
    profiles={
        "uniform": {0: .5, 1: .5},
        "random": {0: .3, 1: .7},
        "unbalanced_v1": {0: .95, 1: .05},
        "unbalanced_v2": {0: .05, 1: .95},
    },
)

ALL_DATASETS = [CIFAR10, FMNIST, COVERTYPE, FINANCIAL_SENTIMENT, SENTIMENT140]
DATASETS_BY_NAME = {d.name: d for d in ALL_DATASETS}
