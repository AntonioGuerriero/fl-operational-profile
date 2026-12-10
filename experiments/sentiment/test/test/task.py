"""test: A Flower / TensorFlow app."""

import os

import json

import keras
import numpy as np
import random as py_random
import tensorflow as tf
from keras import layers
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from config import MAX_LEN, NUM_WORDS, EMBEDDING_DIMS, OOV_TOKEN, RUN_SEED
import datasets
from datasets import Dataset, DatasetDict

# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
RANDOM_SEED = 42

# --- T3: seed fissati e registrati ---------------------------------------
# PYTHONHASHSEED va fissato PRIMA dell'avvio del processo Python (una modifica
# a os.environ qui non lo renderebbe effettivo): il valore atteso viene solo
# verificato/registrato. La variabile va esportata nella shell che lancia
# `flwr run` (vedi run_pipeline.sh).
print(f"[seed] PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<non impostato: vedi run_pipeline.sh>')}")
print(f"[seed] RUN_SEED={RUN_SEED}")
py_random.seed(RUN_SEED)
np.random.seed(RUN_SEED)
tf.random.set_seed(RUN_SEED)

# --- T1: tokenizer condiviso, mai rifittato -------------------------------
_TOKENIZER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tokenizer_sentiment140.json",
)
_shared_tokenizer = None


def _load_shared_tokenizer():
    global _shared_tokenizer
    if _shared_tokenizer is None:
        if not os.path.exists(_TOKENIZER_PATH):
            raise FileNotFoundError(
                f"Tokenizer condiviso non trovato in {_TOKENIZER_PATH}. "
                "Eseguire prima `python prepare_tokenizer.py` (T1 fix) dalla "
                "cartella sentiment/test/ per fittarlo una sola volta sul "
                "corpus di training globale."
            )
        with open(_TOKENIZER_PATH) as f:
            _shared_tokenizer = tokenizer_from_json(f.read())
    return _shared_tokenizer

# embeddings_dims = 32
# NUM_WORDS = 10000        # Top 10k words based on central analysis
# MAX_LEN = 50             # Padding/truncation length

def load_model(num_words = NUM_WORDS, max_len = MAX_LEN):
    model = keras.Sequential([
        layers.Embedding(num_words, EMBEDDING_DIMS, input_length=max_len),
        layers.Dropout(0.5),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dropout(0.5),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", metrics=["accuracy"], loss="binary_crossentropy")
    return model


fds = None  # Cache FederatedDataset

def load_data(partition_id, num_partitions):
    # Download and partition dataset
    # Only initialize `FederatedDataset` once
    global fds

    if fds is None:
        partitioner = IidPartitioner(num_partitions=1)
        fds = FederatedDataset(
            dataset="stanfordnlp/sentiment140",
            partitioners={"train": partitioner},
        )

    
   # Load the full dataset once
    full_dataset = fds.load_partition(0, "train")
    full_dataset.set_format("pandas")
    df = full_dataset[:]

    # Separate classes
    df_pos = df[df["sentiment"] == 4]
    df_neg = df[df["sentiment"] == 0]

    # Sample 500k from each class for balance
    df_pos_sampled = df_pos.sample(n=500_000, random_state=RANDOM_SEED)
    df_neg_sampled = df_neg.sample(n=500_000, random_state=RANDOM_SEED)

    # Combine and shuffle
    df_balanced = pd.concat([df_pos_sampled, df_neg_sampled]).sample(
        frac=1.0, random_state=RANDOM_SEED
    ).reset_index(drop=True)

    tds = Dataset.from_pandas(df_balanced)

    # Re-partition the balanced 1M set
    partitioner_new = IidPartitioner(num_partitions=num_partitions)
    partitioner_new.dataset = tds

    partition = partitioner_new.load_partition(partition_id)
    partition.set_format("pandas")
    
    print("*******************")
    print(partition)
    print("*******************")
    
    #sentences_sq, num_words, max_len = preprocessing(partition["text"])
    sentences_sq = preprocessing(partition["text"])
    #print(sentences_sq)
    df = pd.DataFrame()
    df["sentiment"] = partition["sentiment"].replace(4, 1)
    labels = df["sentiment"].to_numpy()
    #print(labels)

    # Divide data on each node: 80% train, 20% test
    # T3 fix: split precedentemente senza seed (non riproducibile, uno dei
    # punti individuati in V6). random_state=RUN_SEED e' NUOVO (non esisteva
    # prima), non un random_state=42 gia' presente da lasciare invariato.
    train_sentences, test_sentences, train_labels, test_labels = train_test_split(
        sentences_sq, labels, test_size=0.2, random_state=RUN_SEED
    )
    #partition = partition.train_test_split(test_size=0.2)

    return train_sentences, train_labels, test_sentences, test_labels #, num_words, max_len

def load_data_test():
    # Initilize the test set
    # Only initialize `FederatedDataset` once

    # Load entire train dataset using a single-partition trick
    fds_train = FederatedDataset(
        dataset="stanfordnlp/sentiment140",
        partitioners={"train": IidPartitioner(num_partitions=1)},
    )
    partition = fds_train.load_partition(0, "train")
    partition.set_format("pandas")
    df = partition[:]  # Now contains the full 1.6M rows

    # Continue with your previous balancing logic
    df_pos = df[df["sentiment"] == 4]
    df_neg = df[df["sentiment"] == 0]

    # Same 1M train subset already used
    used_pos = df_pos.sample(n=500_000, random_state=RANDOM_SEED)
    used_neg = df_neg.sample(n=500_000, random_state=RANDOM_SEED)

    # Remaining = not used in training
    df_remaining = pd.concat([
        df_pos.drop(used_pos.index),
        df_neg.drop(used_neg.index)
    ])

    partitioner = IidPartitioner(1)
    fds_t = FederatedDataset(
            dataset="stanfordnlp/sentiment140",
            partitioners={"test": partitioner},
        )
    test_partition = fds_t.load_partition(0, "test")
    test_partition.set_format("pandas")

    df_test = test_partition[:]

    df_combined = pd.concat([df_remaining, df_test]).reset_index(drop=True)
    df_combined = df_combined[df_combined['sentiment'] != 2].reset_index(drop=True)

    sentences_sq = preprocessing(df_combined["text"])
    df = pd.DataFrame()
    df["sentiment"] = df_combined["sentiment"].replace(4, 1)
    labels = df["sentiment"].to_numpy()

    return sentences_sq, labels



def preprocessing(sentences):
    # T1 fix: non si fitta più un Tokenizer nuovo ad ogni chiamata (che dava
    # a ciascun client, e separatamente a test/operational, un vocabolario
    # diverso). Si usa SEMPRE lo stesso tokenizer, fittato una sola volta da
    # prepare_tokenizer.py sul corpus di training globale e caricato da disco.
    sentence_tokenizer = _load_shared_tokenizer()
    sentences_sq = sentence_tokenizer.texts_to_sequences(sentences)
    sentences_sq = pad_sequences(sentences_sq, maxlen=MAX_LEN, padding="post")
    return sentences_sq

# def load_data(partition_id, num_partitions):
#     # Download and partition dataset
#     # Only initialize `FederatedDataset` once
#     global fds
#     if fds is None:
#         partitioner = IidPartitioner(num_partitions=num_partitions)
#         fds = FederatedDataset(
#             dataset="stanfordnlp/sentiment140",
#             partitioners={"train": partitioner},
#         )

    
#     partition = fds.load_partition(partition_id, "train")
#     partition.set_format("pandas")
    
#     print("*******************")
#     print(partition)
#     print("*******************")
    
#     #sentences_sq, num_words, max_len = preprocessing(partition["text"])
#     sentences_sq = preprocessing(partition["text"])
#     #print(sentences_sq)
#     df = pd.DataFrame()
#     df["sentiment"] = partition["sentiment"].replace(4, 1)
#     labels = df["sentiment"].to_numpy()
#     #print(labels)

#     # Divide data on each node: 80% train, 20% test
#     train_sentences, test_sentences, train_labels, test_labels = train_test_split(sentences_sq, labels, test_size=0.2)
#     #partition = partition.train_test_split(test_size=0.2)

#     return train_sentences, train_labels, test_sentences, test_labels #, num_words, max_len

# def load_data_test():
#     # Initilize the test set
#     # Only initialize `FederatedDataset` once
#     partitioner = IidPartitioner(1)
#     fds = FederatedDataset(
#             dataset="stanfordnlp/sentiment140",
#             partitioners={"test": partitioner},
#         )
#     partition = fds.load_partition(0, "test")
#     partition.set_format("pandas")

#     sentences_sq = preprocessing(partition["text"])
#     df = pd.DataFrame()
#     df["sentiment"] = partition["sentiment"].replace(4, 1)
#     labels = df["sentiment"].to_numpy()

#     return sentences_sq, labels