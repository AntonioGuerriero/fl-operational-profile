import os

NUM_WORDS = 5000
MAX_LEN = 20
EMBEDDING_DIMS = 40
OOV_TOKEN = "<OOV>"

# Reproducibility (T3 / fix branch). RANDOM_SEED=42 in task.py (population:
# which rows go into the balanced training pool) stays fixed, unaffected by
# RUN_SEED, so all multi-seed runs share the same population.
# Overridable via the RUN_SEED environment variable for the multi-seed sweep.
RUN_SEED = int(os.environ.get("RUN_SEED", "42"))