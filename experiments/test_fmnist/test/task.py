"""test: A Flower / TensorFlow app."""

import os

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner

import random
#random.seed(10)

# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# --- T3: seed fissati e registrati (stesso schema gia' applicato a
# Covertype/Financial Sentiment/Sentiment140). Overridable via RUN_SEED per
# lo sweep multi-seed. -------------------------------------------------------
RUN_SEED = int(os.environ.get("RUN_SEED", "42"))
print(f"[seed] PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<non impostato: vedi run_pipeline.sh>')}")
print(f"[seed] RUN_SEED={RUN_SEED}")
random.seed(RUN_SEED)
np.random.seed(RUN_SEED)
tf.random.set_seed(RUN_SEED)


def load_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),  # Grayscale image
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),     # Optional dense layer
        layers.Dense(10, activation="softmax"),   # 10 classes
    ])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


fds = None  # Cache FederatedDataset


def load_data(partition_id, num_partitions):
    # Download and partition dataset
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="zalando-datasets/fashion_mnist",
            partitioners={"train": partitioner},
        )
    partition = fds.load_partition(partition_id, "train")
    partition.set_format("numpy")

    # Divide data on each node: 80% train, 20% test
    # T3 fix: split precedentemente senza seed (uno dei punti individuati in
    # V6). seed=RUN_SEED e' NUOVO, varia fra i 5 seed dello sweep.
    partition = partition.train_test_split(test_size=0.2, seed=RUN_SEED)
    x_train, y_train = partition["train"]["image"] / 255.0, partition["train"]["label"]
    x_test, y_test = partition["test"]["image"] / 255.0, partition["test"]["label"]
    return x_train, y_train, x_test, y_test

def load_data_test():
    # Initilize the test set
    # Only initialize `FederatedDataset` once
    partitioner = IidPartitioner(1)
    fds = FederatedDataset(
            dataset="zalando-datasets/fashion_mnist",
            partitioners={"test": partitioner},
        )
    partition = fds.load_partition(0, "test")
    partition.set_format("numpy")

    # Take the whole dataset
    x_test, y_test = partition["image"] / 255.0, partition["label"]
    return x_test, y_test
