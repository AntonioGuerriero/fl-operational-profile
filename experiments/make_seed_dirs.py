#!/usr/bin/env python3
"""
Ricrea lo scheletro delle cartelle dei seed (directory + symlink) sotto <radice>/experiments/.

Ogni seed ha la sua cartella di lavoro, da cui girano le fasi 1-4 (training federato, export del pool,
campioni operazionali, valutazione): contiene symlink al codice e ai file condivisi del dataset
(test/, pyproject.toml, tokenizer, config.py, ...) perche' gli script leggono tutto dalla cartella
corrente. Finora erano costruite a mano. La tabella SEED_DIRS qui sotto e' la dichiarazione
autorevole: e' scritta nel codice, non letta dall'albero esistente.

  Cartelle create: 25 = 24 usate (5 seed x 5 dataset, Covertype senza il seed 3) + la cartella del seed 3
  di Covertype, escluso dalle analisi perche' degenere ma presente nella repo con i suoi 3 symlink.
  Symlink creati: 85. Per CIFAR10 anche saved_model/ con il link cifar10_5_rounds -> . (export_test_operational.py
  cerca saved_model/cifar10_5_rounds/round5).

Lo script NON crea ne' tocca pesi, CSV o altri output delle fasi: solo directory e symlink.
Idempotente: un link gia' presente col giusto bersaglio e' "ok (gia' presente)"; uno col bersaglio sbagliato,
o un file/cartella vera al posto di un link, e' un errore e non viene sovrascritto.

Uso:
  python3 make_seed_dirs.py [--root RADICE]                 crea sotto RADICE/experiments
  python3 make_seed_dirs.py --root TMP --compare RIF        crea sotto TMP e confronta con l'albero di riferimento RIF
                                                            (struttura + hash dei file puntati); esce 1 se differiscono
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

# (cartella base del dataset, [cartelle dei seed relative alla base], {nome del link: bersaglio RELATIVO alla cartella del seed})
# Il bersaglio e' scritto come nel repo: '../..' per rerun_multiseed/seed_N, '..' per rerun_v2.
def _links(depth, names):
    up = "../" * depth
    return {n: up + n for n in names}


MS = [f"rerun_multiseed/seed_{s}" for s in (1, 2, 3, 4)]
SEED_DIRS = {
    "CIFAR10": ("test_cifar10", [f"rerun_multiseed/seed_{s}" for s in (1, 2, 3, 4, 42)], 2,
                ["test", "pyproject.toml"], {"saved_model/cifar10_5_rounds": "."}),
    "FMNIST": ("test_fmnist", [f"rerun_multiseed/seed_{s}" for s in (1, 2, 3, 4, 42)], 2,
               ["test", "pyproject.toml"], {}),
    "Covertype": ("tabular_covertype", ["rerun_v2"] + MS, None,
                  ["test", "pyproject.toml", "covertype.csv"], {}),
    "FinancialSentiment": ("financial_sentiment/test", ["rerun_v2"] + MS, None,
                           ["test", "pyproject.toml", "config.py", "text_cleaning.py", "tokenizer_financial_sentiment.json"], {}),
    "Sentiment140": ("sentiment/test", ["rerun_v2"] + MS, None,
                     ["test", "pyproject.toml", "config.py", "tokenizer_sentiment140.json"], {}),
}
EXPECTED_DIRS, EXPECTED_LINKS = 25, 85


def plan():
    """Elenco (percorso relativo a experiments/, 'dir' | 'link', bersaglio)."""
    out = []
    for ds, (base, seeds, depth, shared, extra) in SEED_DIRS.items():
        for sd in seeds:
            d = f"{base}/{sd}"
            out.append((d, "dir", None))
            up = "../" * (sd.count("/") + 1)       # profondita' della cartella del seed sotto la base
            for n in shared:
                out.append((f"{d}/{n}", "link", up + n))
            for n, tgt in extra.items():
                out.append((f"{d}/{os.path.dirname(n)}", "dir", None))
                out.append((f"{d}/{n}", "link", tgt))
    seed_dirs = {f"{base}/{sd}" for base, seeds, *_ in SEED_DIRS.values() for sd in seeds}
    links = [x for x in out if x[1] == "link"]
    assert len(seed_dirs) == EXPECTED_DIRS and len(links) == EXPECTED_LINKS, (len(seed_dirs), len(links))
    return out


def apply(root, log=print):
    exp = Path(root) / "experiments"
    n_new = n_ok = 0
    for rel, kind, tgt in plan():
        p = exp / rel
        if kind == "dir":
            if p.is_symlink() or (p.exists() and not p.is_dir()):
                raise SystemExit(f"ERRORE: {rel} esiste e non e' una cartella")
            if p.is_dir():
                n_ok += 1
            else:
                p.mkdir(parents=True)
                n_new += 1
                log(f"  creata   {rel}/")
        else:
            if p.is_symlink():
                cur = os.readlink(p)
                if cur != tgt:
                    raise SystemExit(f"ERRORE: {rel} punta a '{cur}' invece di '{tgt}': non lo sovrascrivo")
                n_ok += 1
            elif p.exists():
                raise SystemExit(f"ERRORE: {rel} esiste ed e' un file/cartella vera: non lo sovrascrivo")
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(tgt, p)
                n_new += 1
                log(f"  link     {rel} -> {tgt}")
    log(f"{n_new} elementi creati, {n_ok} gia' presenti (ok)")
    return n_new, n_ok


# ----------------------------------------------------------------------------------- confronto
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _hash_target(p):
    """File: sha256. Cartella: sha256 dell'elenco ordinato (percorso relativo, sha256) di tutti i file."""
    p = Path(p)
    if not p.exists():
        return "BERSAGLIO ASSENTE"
    if p.is_file():
        return _sha(p)
    items = []
    for dp, dn, fn in os.walk(p):
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fn):
            if f.endswith(".pyc"):
                continue
            full = Path(dp) / f
            items.append(f"{full.relative_to(p)}:{_sha(full)}")
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def snapshot(root):
    """Tutti i symlink presenti nelle cartelle dei seed di <root>/experiments, scoperti dal filesystem."""
    exp = Path(root) / "experiments"
    seed_dirs = []
    for ds, (base, seeds, *_rest) in SEED_DIRS.items():
        seed_dirs += [exp / base / sd for sd in seeds]
    snap = {}
    for sd in seed_dirs:
        if not sd.is_dir():
            snap[str(sd.relative_to(exp)) + "/"] = "CARTELLA ASSENTE"
            continue
        for dp, dn, fn in os.walk(sd):
            dn[:] = [d for d in dn if d not in ("__pycache__",)]
            for name in dn + fn:
                full = Path(dp) / name
                if full.is_symlink():
                    # un link che punta alla cartella che lo contiene (saved_model/cifar10_5_rounds -> .) ha come
                    # "bersaglio" una cartella piena di output delle fasi (i pesi): se ne confronta la struttura
                    # (si risolve su se stessa), non il contenuto
                    if os.path.realpath(full) == os.path.realpath(full.parent):
                        snap[str(full.relative_to(exp))] = (os.readlink(full), "AUTO-RIFERIMENTO alla propria cartella")
                    else:
                        snap[str(full.relative_to(exp))] = (os.readlink(full), _hash_target(full))
    return snap


def compare(new_root, ref_root, log=print):
    new, ref = snapshot(new_root), snapshot(ref_root)
    only_new, only_ref = sorted(set(new) - set(ref)), sorted(set(ref) - set(new))
    diff = [k for k in set(new) & set(ref) if new[k] != ref[k]]
    n_links = len([k for k in ref if isinstance(ref[k], tuple)])
    log(f"symlink nel riferimento: {n_links}; nel nuovo albero: {len([k for k in new if isinstance(new[k], tuple)])}")
    log(f"solo nel nuovo: {len(only_new)}; solo nel riferimento: {len(only_ref)}; con bersaglio o hash diverso: {len(diff)}")
    for k in only_new[:5]:
        log(f"  SOLO NUOVO  {k} {new[k]}")
    for k in only_ref[:5]:
        log(f"  SOLO RIF.   {k} {ref[k]}")
    for k in sorted(diff)[:5]:
        log(f"  DIVERSO     {k}\n     nuovo {new[k]}\n     rif.  {ref[k]}")
    bad_t = [k for k in new if isinstance(new[k], tuple) and new[k][1] == "BERSAGLIO ASSENTE"]
    if bad_t:
        log(f"  {len(bad_t)} link con bersaglio assente nel nuovo albero (es. {bad_t[0]})")
    return not (only_new or only_ref or diff or bad_t), n_links


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--compare", default=None, help="radice dell'albero di riferimento")
    a = ap.parse_args()
    apply(a.root)
    if a.compare:
        ok, n = compare(a.root, a.compare)
        print("IDENTICO al riferimento (struttura e hash dei file puntati)" if ok else "DIVERSO dal riferimento")
        sys.exit(0 if ok else 1)
