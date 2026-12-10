"""Radice del progetto, derivata dalla posizione di questo file (nessun percorso fisso)."""
import os
from pathlib import Path


def project_root() -> Path:
    """FLOP_ROOT se impostata; altrimenti la cartella che contiene finetune_operational/.

    Equivale a risalire fino alla cartella con .git, ma funziona anche su una copia
    senza .git (archivio, export) e non puo' fermarsi su un repository esterno.
    """
    env = os.environ.get("FLOP_ROOT")
    root = Path(env).expanduser().resolve() if env else Path(__file__).resolve().parent.parent
    if not (root / "finetune_operational" / "dataset_specs.py").is_file():
        raise FileNotFoundError(f"{root} non e' la radice del progetto (manca finetune_operational/dataset_specs.py)"
                                + (" — controllare FLOP_ROOT" if env else ""))
    return root
