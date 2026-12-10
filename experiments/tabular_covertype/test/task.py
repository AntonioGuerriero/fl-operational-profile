"""test: A Flower / TensorFlow app."""

import os

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
import pandas as pd
from datasets import Dataset, DatasetDict
import datasets
from sklearn.preprocessing import StandardScaler
import random
#random.seed(10)

# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

RANDOM_SEED = 42  # popolazione: .sample(random_state=...) - fisso, MAI variato fra seed

# --- T3: seed fissati e registrati -----------------------------------------
# RUN_SEED e' distinto da RANDOM_SEED: controlla SOLO la stocasticita' di
# training/campionamento (init pesi, split locale 80/20), non quali righe
# finiscono nel pool bilanciato (RANDOM_SEED, invariato). Cosi' il multi-seed
# sweep (5 seed) confronta run con la STESSA popolazione ma diversa
# stocasticita' di training, isolando il rumore dal disegno sperimentale.
RUN_SEED = int(os.environ.get("RUN_SEED", "42"))
print(f"[seed] PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<non impostato: vedi run_pipeline.sh>')}")
print(f"[seed] RANDOM_SEED={RANDOM_SEED} (popolazione, fisso)")
print(f"[seed] RUN_SEED={RUN_SEED} (stocasticita' di training)")
random.seed(RUN_SEED)
np.random.seed(RUN_SEED)
tf.random.set_seed(RUN_SEED)

def load_model():
    # T4 fix: era Dense(8, ...) con solo 7 classi realmente presenti nei dati
    # (cover_type 0-6). L'ottava unita' non riceveva mai segnale di training
    # (verificato: probabilita' softmax trascurabile, mai argmax). Corretto
    # in Dense(7, ...) - i pesi cambiano forma, richiede un retrain.
    model = keras.Sequential([
        keras.Input(shape=(54,)),
        layers.Dense(256, activation='relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(7, activation='softmax')
])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


fds = None  # Cache FederatedDataset

def load_data(partition_id, num_partitions):
    # Download and partition dataset
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        #ds = pd.DataFrame(datasets.load_dataset("mstz/covertype", "covertype")['train'])
        #ds.to_csv('covertype.csv', index=False)
        ds = pd.read_csv('covertype.csv')

        # print(ds)

        # Separate classes
        df_6 = ds[ds["cover_type"] == 6]
        df_5 = ds[ds["cover_type"] == 5]
        df_4 = ds[ds["cover_type"] == 4]
        df_3 = ds[ds["cover_type"] == 3]
        df_2 = ds[ds["cover_type"] == 2]
        df_1 = ds[ds["cover_type"] == 1]
        df_0 = ds[ds["cover_type"] == 0]

        # Sample 20k from each class for balance
        df_6_sampled = df_6.sample(n=2000, random_state = RANDOM_SEED)
        df_5_sampled = df_5.sample(n=2000, random_state = RANDOM_SEED)
        df_4_sampled = df_4.sample(n=2000, random_state = RANDOM_SEED)
        df_3_sampled = df_3.sample(n=2000, random_state = RANDOM_SEED)
        df_2_sampled = df_2.sample(n=2000, random_state = RANDOM_SEED)
        df_1_sampled = df_1.sample(n=2000, random_state = RANDOM_SEED)
        df_0_sampled = df_0.sample(n=2000, random_state = RANDOM_SEED)

        df_balanced = pd.concat([df_6_sampled, df_5_sampled, df_4_sampled, df_3_sampled, df_2_sampled, df_1_sampled, df_0_sampled]).sample(
            frac=1.0, random_state=RANDOM_SEED
        ).reset_index(drop=True)

        fds = Dataset.from_pandas(df_balanced)

    partitioner_new = IidPartitioner(num_partitions=num_partitions)
    partitioner_new.dataset = fds

    partition = partitioner_new.load_partition(partition_id)

    partition.set_format("pandas")

    # print(partition)

    # Divide data on each node: 80% train, 20% test
    # T3 fix: split precedentemente senza seed (uno dei punti individuati in
    # V6). seed=RUN_SEED (stocasticita', varia fra seed), non RANDOM_SEED
    # (popolazione, fisso) e non un random_state=42 gia' presente prima.
    partition = partition.train_test_split(test_size=0.2, seed=RUN_SEED)
    x_train, y_train = partition["train"].to_pandas().drop(columns=["cover_type"]), partition["train"]["cover_type"]
    x_test, y_test = partition["test"].to_pandas().drop(columns=["cover_type"]), partition["test"]["cover_type"]
    return x_train, y_train, x_test, y_test

def load_data_test():
    # Initilize the test set
    # Only initialize `FederatedDataset` once
    partitioner = IidPartitioner(1)
    #ds = pd.DataFrame(datasets.load_dataset("mstz/covertype", "covertype")['train'])
    #ds.to_csv('covertype.csv', index=False)
    ds = pd.read_csv('covertype.csv')

    # Separate classes
    df_6 = ds[ds["cover_type"] == 6]
    df_5 = ds[ds["cover_type"] == 5]
    df_4 = ds[ds["cover_type"] == 4]
    df_3 = ds[ds["cover_type"] == 3]
    df_2 = ds[ds["cover_type"] == 2]
    df_1 = ds[ds["cover_type"] == 1]
    df_0 = ds[ds["cover_type"] == 0]

    # Sample 20k from each class for balance
    used_df_6_sampled = df_6.sample(n=2000, random_state = RANDOM_SEED)
    used_df_5_sampled = df_5.sample(n=2000, random_state = RANDOM_SEED)
    used_df_4_sampled = df_4.sample(n=2000, random_state = RANDOM_SEED)
    used_df_3_sampled = df_3.sample(n=2000, random_state = RANDOM_SEED)
    used_df_2_sampled = df_2.sample(n=2000, random_state = RANDOM_SEED)
    used_df_1_sampled = df_1.sample(n=2000, random_state = RANDOM_SEED)
    used_df_0_sampled = df_0.sample(n=2000, random_state = RANDOM_SEED)

    df_remaining= pd.concat([df_6.drop(used_df_6_sampled.index), df_5.drop(used_df_5_sampled.index), df_4.drop(used_df_4_sampled.index), df_3.drop(used_df_3_sampled.index), df_2.drop(used_df_2_sampled.index), df_1.drop(used_df_1_sampled.index), df_0.drop(used_df_0_sampled.index)]).sample(
        frac=1.0, random_state=RANDOM_SEED
    ).reset_index(drop=True)

    
    x_test, y_test = df_remaining.drop(columns=["cover_type"]), df_remaining["cover_type"]

    return x_test, y_test
