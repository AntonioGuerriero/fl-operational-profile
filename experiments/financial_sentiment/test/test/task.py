"""test: A Flower / TensorFlow app."""

import os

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
# from sklearn.utils import shuffle
from config import MAX_LEN, NUM_WORDS, EMBEDDING_DIMS, OOV_TOKEN, RUN_SEED
# import datasets
# from datasets import Dataset, DatasetDict
from text_cleaning import clean_corpus
from sklearn.preprocessing import LabelEncoder
import datasets
from datasets import Dataset, DatasetDict

# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
RANDOM_SEED = 42

# --- T3: seed fissati e registrati ---------------------------------------
print(f"[seed] PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<non impostato: vedi run_pipeline.sh>')}")
print(f"[seed] RUN_SEED={RUN_SEED}")
py_random.seed(RUN_SEED)
np.random.seed(RUN_SEED)
tf.random.set_seed(RUN_SEED)

# --- T2: tokenizer condiviso al posto di one_hot() ------------------------
# one_hot() di Keras usa hash() di Python (non deterministico fra processi
# senza PYTHONHASHSEED fissato): sostituito da un Tokenizer fittato una sola
# volta (prepare_tokenizer.py) e caricato identico ovunque, stessa classe di
# fix di T1/Sentiment140 - la classe di problema sparisce, non solo l'effetto.
_TOKENIZER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tokenizer_financial_sentiment.json",
)
_shared_tokenizer = None


def _load_shared_tokenizer():
    global _shared_tokenizer
    if _shared_tokenizer is None:
        if not os.path.exists(_TOKENIZER_PATH):
            raise FileNotFoundError(
                f"Tokenizer condiviso non trovato in {_TOKENIZER_PATH}. "
                "Eseguire prima `python prepare_tokenizer.py` (T2 fix) dalla "
                "cartella financial_sentiment/test/ per fittarlo una sola "
                "volta sul corpus di training globale."
            )
        with open(_TOKENIZER_PATH) as f:
            _shared_tokenizer = tokenizer_from_json(f.read())
    return _shared_tokenizer

# embeddings_dims = 32
# NUM_WORDS = 10000        # Top 10k words based on central analysis
# MAX_LEN = 50             # Padding/truncation length
# https://www.kaggle.com/code/swas06/bidirectionallstm
def load_model(num_words = NUM_WORDS, max_len = MAX_LEN):
    model = keras.Sequential([
        layers.Embedding(num_words, EMBEDDING_DIMS, input_length=max_len),
        layers.Bidirectional(layers.LSTM(100)),
        layers.Dropout(0.3),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
    return model


fds = None  # Cache FederatedDataset

# def load_data(partition_id, num_partitions):
#     # Download and partition dataset
#     # Only initialize `FederatedDataset` once
#     global fds

#     if fds is None:
#         partitioner = IidPartitioner(num_partitions=num_partitions)
#         fds = FederatedDataset(
#             dataset="zeroshot/twitter-financial-news-sentiment",
#             partitioners={"train": partitioner},
#         )

    
#     partition = fds.load_partition(partition_id, "train")
#     partition.set_format("pandas")

#     print(partition)

#     x,y = preprocessing(partition)

#     x_train, x_test, y_train, y_test = train_test_split(
#         x, y, test_size=0.2, random_state=RANDOM_SEED
#     )

#     return x_train, y_train, x_test, y_test

def load_data(partition_id, num_partitions):
    # Download and partition dataset
    # Only initialize `FederatedDataset` once
    global fds

    if fds is None:
        partitioner = IidPartitioner(num_partitions=1)
        fds = FederatedDataset(
            dataset="zeroshot/twitter-financial-news-sentiment",
            partitioners={"train": partitioner},
        )

    
    full_dataset = fds.load_partition(0, "train")
    full_dataset.set_format("pandas")
    df = full_dataset[:]

    # Separate classes
    df_0 = df[df["label"] == 0]
    df_1 = df[df["label"] == 1]
    df_2 = df[df["label"] == 2]

    # Sample 1400 from each class for balance
    df_0_sampled = df_0.sample(n=1400, random_state=RANDOM_SEED)
    df_1_sampled = df_1.sample(n=1400, random_state=RANDOM_SEED)
    df_2_sampled = df_2.sample(n=1400, random_state=RANDOM_SEED)

    # Combine and shuffle
    df_balanced = pd.concat([df_0_sampled, df_1_sampled, df_2_sampled]).sample(
        frac=1.0, random_state=RANDOM_SEED
    ).reset_index(drop=True)

    tds = Dataset.from_pandas(df_balanced)

    # Re-partition the balanced set
    partitioner_new = IidPartitioner(num_partitions=num_partitions)
    partitioner_new.dataset = tds

    partition = partitioner_new.load_partition(partition_id)
    partition.set_format("pandas")
    
    print("*******************")
    print(partition)
    print("*******************")

    x,y = preprocessing(partition)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y , random_state=RANDOM_SEED
    )

    return x_train, y_train, x_test, y_test

def load_data_test():
    # Initilize the test set
    partitioner = IidPartitioner(num_partitions=1)
    fds = FederatedDataset(
            dataset="zeroshot/twitter-financial-news-sentiment",
            partitioners={"train": partitioner},
        )

    
    full_dataset = fds.load_partition(0, "train")
    full_dataset.set_format("pandas")
    df = full_dataset[:]

    # Separate classes
    df_0 = df[df["label"] == 0]
    df_1 = df[df["label"] == 1]
    df_2 = df[df["label"] == 2]

    # Sample 1400 from each class for balance
    used_df_0_sampled = df_0.sample(n=1400, random_state=RANDOM_SEED)
    used_df_1_sampled = df_1.sample(n=1400, random_state=RANDOM_SEED)
    used_df_2_sampled = df_2.sample(n=1400, random_state=RANDOM_SEED)

    # Combine and shuffle
    df_remaining = pd.concat([df_0.drop(used_df_0_sampled.index),df_1.drop(used_df_1_sampled.index),df_2.drop(used_df_2_sampled.index)])

    partitioner = IidPartitioner(1)
    fds = FederatedDataset(
            dataset="zeroshot/twitter-financial-news-sentiment",
            partitioners={"validation": partitioner},
        )
    partition = fds.load_partition(0, "validation")
    partition.set_format("pandas")

    df_test = partition[:]

    df_combined = pd.concat([df_remaining, df_test]).reset_index(drop=True)

    x_test, y_test = preprocessing(df_combined)

    return x_test, y_test



def preprocessing(df):
    # Encode labels
    # print(df['label'])
    # encoder = LabelEncoder()
    # df['label'] = encoder.fit_transform(df['label'])
    # print(df['label'])

    # Text preprocessing and stemming - invariato, fattorizzato in
    # text_cleaning.clean_corpus() cosi' e' identico a quello usato da
    # prepare_tokenizer.py per fittare il tokenizer.
    corpus = clean_corpus(df['text'])

    # T2 fix: era one_hot(doc, NUM_WORDS) per ogni documento (hashing non
    # deterministico fra processi). Ora si usa il tokenizer condiviso,
    # fittato una sola volta sul corpus di training globale.
    sentence_tokenizer = _load_shared_tokenizer()
    onehot_repr = sentence_tokenizer.texts_to_sequences(corpus)
    embedded_docs = pad_sequences(onehot_repr, padding='pre', maxlen=MAX_LEN)

    # Convert to arrays
    X = np.array(embedded_docs)
    y = np.array(df['label'])

    return X, y

