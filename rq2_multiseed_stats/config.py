"""
Configurazione del ricalcolo dei test RQ2 (Metodo I vs Metodo II) con l'unita'
di replica corretta (il seed, non la singola ripetizione). Nessun nome di
profilo e' scritto qui: viene scoperto dal filesystem in discovery.py.

Verifica di equivalenza rerun_v2 <-> rerun_multiseed (per Sentiment140,
Financial Sentiment, Covertype, i tre dataset dove rerun_multiseed/seed_42/
non esiste): documentata in verifica_equivalenza.md in questa stessa cartella.
In sintesi: nessuno di questi 3 dataset ha task.py/config.py/tokenizer diversi
fra i due run (Sentiment140/Fin.Sent.: file mai toccati fra i due commit,
md5 identico; Covertype: task.py e' stato modificato fra i due run per un
refactor RANDOM_SEED->RUN_SEED il cui default e' "42", lo stesso valore
hardcoded prima del refactor - stesso comportamento per seed=42 in entrambe
le versioni, confermato anche dal seed_info_*.json scritto da rerun_v2
stesso, che registra seed=42).
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "finetune_operational"))
from project_root import project_root  # noqa: E402

PROJECT_ROOT = project_root()


@dataclass
class DatasetPaths:
    name: str
    root: Path              # cartella base del dataset
    seed42_dir: Path         # cartella operational_samples/ per il seed 42
    multiseed_dir: Path      # cartella rerun_multiseed/ (contiene seed_<N>/)
    other_seeds: tuple       # seed diversi da 42 da cercare in multiseed_dir


DATASETS = [
    DatasetPaths(
        name="CIFAR10",
        root=PROJECT_ROOT / "experiments/test_cifar10",
        seed42_dir=PROJECT_ROOT / "experiments/test_cifar10/rerun_multiseed/seed_42/operational_samples",
        multiseed_dir=PROJECT_ROOT / "experiments/test_cifar10/rerun_multiseed",
        other_seeds=(1, 2, 3, 4),
    ),
    DatasetPaths(
        name="FMNIST",
        root=PROJECT_ROOT / "experiments/test_fmnist",
        seed42_dir=PROJECT_ROOT / "experiments/test_fmnist/rerun_multiseed/seed_42/operational_samples",
        multiseed_dir=PROJECT_ROOT / "experiments/test_fmnist/rerun_multiseed",
        other_seeds=(1, 2, 3, 4),
    ),
    DatasetPaths(
        name="Sentiment140",
        root=PROJECT_ROOT / "experiments/sentiment/test",
        seed42_dir=PROJECT_ROOT / "experiments/sentiment/test/rerun_v2/operational_samples",
        multiseed_dir=PROJECT_ROOT / "experiments/sentiment/test/rerun_multiseed",
        other_seeds=(1, 2, 3, 4),
    ),
    DatasetPaths(
        name="FinancialSentiment",
        root=PROJECT_ROOT / "experiments/financial_sentiment/test",
        seed42_dir=PROJECT_ROOT / "experiments/financial_sentiment/test/rerun_v2/operational_samples",
        multiseed_dir=PROJECT_ROOT / "experiments/financial_sentiment/test/rerun_multiseed",
        other_seeds=(1, 2, 3, 4),
    ),
    DatasetPaths(
        name="Covertype",
        root=PROJECT_ROOT / "experiments/tabular_covertype",
        seed42_dir=PROJECT_ROOT / "experiments/tabular_covertype/rerun_v2/operational_samples",
        multiseed_dir=PROJECT_ROOT / "experiments/tabular_covertype/rerun_multiseed",
        other_seeds=(1, 2, 4),  # seed 3 escluso esplicitamente, vedi sotto
    ),
]

# Seed esclusi per dataset, esplicito e commentato (non dedotto silenziosamente).
# Covertype seed 3: training degenere, documentato in
# experiments/tabular_covertype/rerun_multiseed/seed_3/sanity_check.json
# ("degenerate": true, test_accuracy=0.347, per_class_accuracy_min=0.0).
EXCLUDED_SEEDS = {
    "Covertype": [3],
}

ALPHA = 0.05

# File di riferimento gia' verificato contro la tabella del paper,
# usato per l'assert di regressione su ED1_mean/ED2_mean.
REFERENCE_TABLE = PROJECT_ROOT / "experiments/analisi/partB_bias_variance_table.csv"
REFERENCE_TOLERANCE = 1e-4

OUT_DIR = Path(__file__).resolve().parent / "results"
