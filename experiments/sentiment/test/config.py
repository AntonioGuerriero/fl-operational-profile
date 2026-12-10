import os

NUM_WORDS = 10000
MAX_LEN = 50
EMBEDDING_DIMS = 32
OOV_TOKEN = "<OOV>"

# Reproducibility (T3 / fix branch): single seed used for every random source
# (np.random, random, tf.random, PYTHONHASHSEED, and the previously-unseeded
# 80/20 local train/hold-out split). The random_state=42 already used for the
# class-balancing samples in task.py (population: which rows go into the
# balanced training pool) is a SEPARATE, deliberately fixed constant -
# unaffected by RUN_SEED, so all multi-seed runs share the same population
# and only the training/sampling stochasticity varies.
# Overridable via the RUN_SEED environment variable for the multi-seed sweep
# (5 seeds per rerun dataset); defaults to 42 to match the single-run rerun.
RUN_SEED = int(os.environ.get("RUN_SEED", "42"))