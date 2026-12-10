"""
T1 fix (Sentiment140): fit ONE tokenizer, once, on the global balanced
training corpus, and persist it to disk so that every downstream consumer
(each client's load_data(), and load_data_test() used for test_set.csv /
operational_set.csv) reuses the exact same word->index mapping instead of
fitting a brand-new Tokenizer on whatever text happens to be passed in.

Run this once, before `flwr run`, from the `sentiment/test/` directory
(the Flower app root, same place pyproject.toml lives):

    PYTHONHASHSEED=42 python prepare_tokenizer.py

It writes:
  - tokenizer_sentiment140.json   (the fitted Tokenizer, via tokenizer.to_json())
  - tokenizer_sentiment140_info.json  (metadata: seed, corpus size, vocab size, num_words, oov_token)

Nothing under task.py/client_app.py/server_app.py fits a Tokenizer anymore;
they only load this file.
"""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from tensorflow.keras.preprocessing.text import Tokenizer

from config import NUM_WORDS, OOV_TOKEN, RUN_SEED

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_sentiment140.json")
OUT_INFO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_sentiment140_info.json")


def build_global_training_corpus():
    """Identical logic to task.py's load_data(): the 1M-tweet balanced pool
    (500k positive + 500k negative, seed=RUN_SEED), BEFORE any per-client
    partitioning. This is "il corpus di training globale" requested by T1 -
    the tokenizer must see the same population the model is actually trained
    on, not a client-local slice and not the held-out test population."""
    fds = FederatedDataset(
        dataset="stanfordnlp/sentiment140",
        partitioners={"train": IidPartitioner(num_partitions=1)},
    )
    full_dataset = fds.load_partition(0, "train")
    full_dataset.set_format("pandas")
    df = full_dataset[:]

    df_pos = df[df["sentiment"] == 4]
    df_neg = df[df["sentiment"] == 0]

    df_pos_sampled = df_pos.sample(n=500_000, random_state=RUN_SEED)
    df_neg_sampled = df_neg.sample(n=500_000, random_state=RUN_SEED)

    df_balanced = pd.concat([df_pos_sampled, df_neg_sampled]).sample(
        frac=1.0, random_state=RUN_SEED
    ).reset_index(drop=True)

    return df_balanced["text"]


def main():
    print(f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<non impostato>')}")
    np.random.seed(RUN_SEED)

    print("Ricostruzione del corpus di training globale bilanciato (1.000.000 tweet)...")
    corpus = build_global_training_corpus()
    print(f"Corpus size: {len(corpus)} documenti")

    tokenizer = Tokenizer(num_words=NUM_WORDS, oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(corpus)

    with open(OUT_JSON, "w") as f:
        f.write(tokenizer.to_json())

    info = {
        "dataset": "Sentiment140",
        "seed": RUN_SEED,
        "corpus_size": int(len(corpus)),
        "num_words_cap": NUM_WORDS,
        "oov_token": OOV_TOKEN,
        "vocab_size_found": len(tokenizer.word_index),
        "tokenizer_json_path": OUT_JSON,
        "sample_word_index_head": dict(list(tokenizer.word_index.items())[:15]),
    }
    with open(OUT_INFO, "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"Tokenizer salvato in: {OUT_JSON}")
    print(f"Vocabolario trovato: {len(tokenizer.word_index)} parole uniche (num_words cap={NUM_WORDS}, oov_token='{OOV_TOKEN}')")
    print(f"Metadata salvati in: {OUT_INFO}")


if __name__ == "__main__":
    main()
