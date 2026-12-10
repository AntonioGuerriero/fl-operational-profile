#!/usr/bin/env python3
"""
Controlla che l'interprete che esegue il lavoro sia l'ambiente del lock (environment-osx64-reference.lock.yml), PRIMA di partire.

Senza questo controllo `make` usa il python che trova (PY) e puo' girare in silenzio con librerie di versioni
diverse da quelle che hanno prodotto i risultati. Qui si confrontano le versioni INSTALLATE con quelle
pinnate nel lock, per i pacchetti che il livello richiesto usa davvero; se una non coincide (o manca) si esce
con 1 e un messaggio che dice cosa fare. Solo libreria standard: deve poter girare anche sul python sbagliato.

Uso: python3 check_env.py [A | A+figure | B]
     python3 check_env.py --specs     verifica che la specifica minima (livello A) e il lock abbiano le stesse versioni
  A          numpy, pandas, scipy, matplotlib (tabelle e figure del paper)
  A+figure   A piu' PyMuPDF (verifica delle 45 figure ricostruite)
  B          A piu' tensorflow, keras, flwr, flwr-datasets, datasets, ray, scikit-learn (analisi dai pesi, training)
"""
import os
import re
import sys

LEVELS = {
    "A": ["numpy", "pandas", "scipy", "matplotlib"],
    "A+figure": ["numpy", "pandas", "scipy", "matplotlib", "pymupdf"],
    "B": ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "tensorflow", "keras", "flwr",
          "flwr-datasets", "datasets", "ray", "pyarrow", "h5py"],
}
LOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "environment-osx64-reference.lock.yml")
MINIMAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "environment-levelA-minimal.yml")


def norm(n):
    return re.sub(r"[-_.]+", "-", n).lower()


def read_lock(path):
    pins = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^\s+- ([A-Za-z0-9_.\-]+)==([^\s#]+)\s*$", line)          # voci pip
        if m:
            pins[norm(m.group(1))] = m.group(2)
            continue
        m = re.match(r"^  - ([A-Za-z0-9_.\-]+)=([^=\s]+)=\S+\s*$", line)         # voci conda: nome=versione=build
        if m:
            pins[norm(m.group(1))] = m.group(2)
    return pins


def installed(name):
    try:
        from importlib.metadata import version, PackageNotFoundError
    except ImportError:                                                           # python < 3.8
        return None
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def check_specs():
    """Le versioni della specifica minima devono essere quelle del lock di riferimento (nessuna deriva fra i due file)."""
    ref, mini = read_lock(LOCK), {}
    for line in open(MINIMAL, encoding="utf-8"):
        m = re.match(r"^\s+- ([A-Za-z0-9_.\-]+)(?:==|=)([^\s#=]+)\s*$", line)
        if m:
            mini[norm(m.group(1))] = m.group(2)
    bad = ["%s: minimale %s, lock %s" % (k, v, ref.get(k)) for k, v in sorted(mini.items()) if ref.get(k) != v]
    missing = [p for p in LEVELS["A+figure"] + ["python"] if norm(p) not in mini]
    if bad or missing or not mini:
        sys.exit("ERRORE: specifica minima e lock non coerenti:\n  - " + "\n  - ".join(
            bad + ["manca nella minimale: %s" % p for p in missing] + (["nessuna voce letta"] if not mini else [])))
    print("specifica minima coerente col lock: %d voci con la stessa versione (%s)" % (len(mini), ", ".join(sorted(mini))))


def main():
    if sys.argv[1:] == ["--specs"]:
        return check_specs()
    level = sys.argv[1] if len(sys.argv) > 1 else "A"
    if level not in LEVELS:
        sys.exit("livello sconosciuto: %s (A, A+figure, B)" % level)
    pins = read_lock(LOCK)
    py_lock = pins.get("python")
    py_now = "%d.%d.%d" % sys.version_info[:3]
    problems = []
    if py_lock and ".".join(py_lock.split(".")[:2]) != ".".join(py_now.split(".")[:2]):
        problems.append("python %s (lock: %s)" % (py_now, py_lock))
    for pkg in LEVELS[level]:
        want, have = pins.get(norm(pkg)), installed(pkg)
        if want is None:
            problems.append("%s non e' nel lock (%s): aggiornare l'elenco in check_env.py" % (pkg, os.path.normpath(LOCK)))
        elif have is None:
            problems.append("%s non installato (lock: %s)" % (pkg, want))
        elif have != want:
            problems.append("%s %s (lock: %s)" % (pkg, have, want))
    if problems:
        sys.stderr.write(
            "\nERRORE: l'interprete %s non e' l'ambiente del lock, livello %s:\n  - %s\n\n"
            "Attivare l'ambiente 'flower' (conda env create -f environment-osx64-reference.lock.yml; conda activate flower) oppure\n"
            "passare l'interprete giusto: make PY=/percorso/dell/ambiente/flower/bin/python ...\n\n"
            % (sys.executable, level, "\n  - ".join(problems)))
        sys.exit(1)
    print("ambiente OK per il livello %s: python %s e %d pacchetti coincidono col lock (%s)"
          % (level, py_now, len(LEVELS[level]), sys.executable))


if __name__ == "__main__":
    main()
