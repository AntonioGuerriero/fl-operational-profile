"""
T2 fix (Financial Sentiment): replace one_hot() (which hashes words with
Python's process-randomized hash()) with the same shared-Tokenizer approach
used for Sentiment140 (T1). This removes the class of problem instead of
pinning PYTHONHASHSEED to paper over it.

Run once, before `flwr run`, from the `financial_sentiment/test/` directory
(the Flower app root):

    PYTHONHASHSEED=42 python prepare_tokenizer.py

Writes:
  - tokenizer_financial_sentiment.json
  - tokenizer_financial_sentiment_info.json
"""
import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from tensorflow.keras.preprocessing.text import Tokenizer

from config import NUM_WORDS, OOV_TOKEN, RUN_SEED
from text_cleaning import clean_corpus

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_financial_sentiment.json")
OUT_INFO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_financial_sentiment_info.json")


def build_global_training_corpus():
    """Identical logic to task.py's load_data(): the 4.200-document balanced
    pool (1.400 per class x 3 classes, seed=RUN_SEED), before per-client
    partitioning - "il corpus di training globale" richiesto da T1/T2."""
    fds = FederatedDataset(
        dataset="zeroshot/twitter-financial-news-sentiment",
        partitioners={"train": IidPartitioner(num_partitions=1)},
    )
    full_dataset = fds.load_partition(0, "train")
    full_dataset.set_format("pandas")
    df = full_dataset[:]

    df_0 = df[df["label"] == 0]
    df_1 = df[df["label"] == 1]
    df_2 = df[df["label"] == 2]

    df_0_sampled = df_0.sample(n=1400, random_state=RUN_SEED)
    df_1_sampled = df_1.sample(n=1400, random_state=RUN_SEED)
    df_2_sampled = df_2.sample(n=1400, random_state=RUN_SEED)

    df_balanced = pd.concat([df_0_sampled, df_1_sampled, df_2_sampled]).sample(
        frac=1.0, random_state=RUN_SEED
    ).reset_index(drop=True)

    return df_balanced["text"]


def main():
    print(f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<non impostato>')}")
    np.random.seed(RUN_SEED)

    print("Ricostruzione del corpus di training globale bilanciato (4.200 documenti)...")
    raw_texts = build_global_training_corpus()
    print("Pulizia testo (regex, lowercase, stopword removal, Porter stemming)...")
    corpus = clean_corpus(raw_texts)
    print(f"Corpus size: {len(corpus)} documenti")

    tokenizer = Tokenizer(num_words=NUM_WORDS, oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(corpus)

    with open(OUT_JSON, "w") as f:
        f.write(tokenizer.to_json())

    info = {
        "dataset": "FinancialSentiment",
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
