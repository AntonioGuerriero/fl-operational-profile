import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# --- T3: seed fissato e registrato (era senza seed: np.random.choice/shuffle
# non riproducibili fra esecuzioni, uno dei punti individuati in V6).
# Overridable via RUN_SEED per lo sweep multi-seed (§1 del task successivo). -
SEED = int(os.environ.get("RUN_SEED", "42"))
np.random.seed(SEED)

def load_aggregated_operational_set(df, N, percentages):
    y_predicted, y_label = build_custom_test_set(df["predicted"], df["actual"], N, percentages)
    print(y_predicted)
    print(y_label)
    print(y_predicted.shape)
    print(y_label.shape)

    return y_predicted, y_label

def evaluate_on_operational_set(df, N, percentages):
    y_predicted, y_label = load_aggregated_operational_set(df, N, percentages)
    acc = accuracy_score(y_label, y_predicted)

    print(f"\nEvaluation on Test Set (Total Samples: {len(y_predicted)}):")
    print(f"   Accuracy = {acc}")

    return y_predicted, y_label, acc

def build_custom_test_set(x, y, total_size, label_percentages):
    print(sum(label_percentages.values()))
    """Build a dataset of size `total_size` with specific class label percentages."""
    assert abs(sum(label_percentages.values()) - 1.0) < 1e-6, "Percentages must sum to 1.0"

    x_custom, y_custom = [], []

    for label, pct in label_percentages.items():
        num_samples = int(total_size * pct)
        label_indices = np.where(y == label)[0]

        if len(label_indices) < num_samples:
            raise ValueError(f"Not enough samples for label {label}: requested {num_samples}, available {len(label_indices)}")

        chosen_indices = np.random.choice(label_indices, size=num_samples, replace=False)
        x_custom.append(x[chosen_indices])
        y_custom.append(y[chosen_indices])

    x_final = np.concatenate(x_custom, axis=0)
    y_final = np.concatenate(y_custom, axis=0)

    # Shuffle the combined dataset
    indices = np.arange(len(x_final))
    np.random.shuffle(indices)
    return x_final[indices], y_final[indices]

def generate_random_class_distribution(num_classes=10, seed=None):
    if seed is not None:
        np.random.seed(seed)

    # Generate random positive values
    raw = np.random.rand(num_classes)

    # Normalize so they sum to 1
    probs = raw / raw.sum()

    # Build the dictionary {0: p0, 1: p1, ..., 9: p9}
    class_distribution = {i: round(prob, 4) for i, prob in enumerate(probs)}

    # Ensure total sums to 1.0 with rounding error corrected
    diff = round(1.0 - sum(class_distribution.values()), 4)
    if diff != 0:
        # Adjust the class with the highest prob
        max_class = max(class_distribution, key=class_distribution.get)
        class_distribution[max_class] = round(class_distribution[max_class] + diff, 4)

    return class_distribution

if __name__ == "__main__":
    list = ["uniform","random","unbalanced_0to3","unbalanced_3to6"]
    for dist in list:
        df_op = pd.read_csv("operational_set.csv", index_col="sample_id")
        print(df_op)
        if(dist == "uniform"):
            percentages = { #N=1000 (total number of samples in the test set per class)
            0: 0.14, # 0.7269999980926514 # 10% of label 0
            1: 0.14, # 0.8130000233650208 # 10% of label 1
            2: 0.15, # 0.6010000109672546
            3: 0.15, # 0.5299999713897705
            4: 0.14, # 0.6359999775886536
            5: 0.14, # 0.7200000286102295
            6: 0.14, # 0.796999990940094
            }
        elif(dist == "random"):
            # percentages = generate_random_class_distribution(7)
            percentages = {0: 0.21, 1: 0.11, 2: 0.18, 3: 0.09, 4: 0.15, 5: 0.08, 6: 0.18}
        elif(dist == "unbalanced_0to3"):
            percentages = { #N=1000 (total number of samples in the test set per class)
            0: 0.25, # 0.7269999980926514 # 10% of label 0
            1: 0.24, # 0.8130000233650208 # 10% of label 1
            2: 0.24, # 0.6010000109672546
            3: 0.24, # 0.5299999713897705
            4: 0.01, # 0.6359999775886536
            5: 0.01, # 0.7200000286102295
            6: 0.01, # 0.796999990940094
            }
        else:
            percentages = { #N=1000 (total number of samples in the test set per class)
            0: 0.01, # 0.7269999980926514 # 10% of label 0
            1: 0.01, # 0.8130000233650208 # 10% of label 1
            2: 0.01, # 0.6010000109672546
            3: 0.24, # 0.5299999713897705
            4: 0.24, # 0.6359999775886536
            5: 0.24, # 0.7200000286102295
            6: 0.25, # 0.796999990940094
            }

        print(percentages)

        N = 200  # total test dataset size
        path = dist
        os.makedirs("operational_samples/"+path, exist_ok=True)

        df = pd.DataFrame(columns=["rep", "accuracy"])
        rep=0
        for i in range(0,30):
            rep=i+1
            y_predicted, y_label, acc = evaluate_on_operational_set(df_op, N, percentages)
            df = pd.concat([df, pd.DataFrame([{"rep": rep, "accuracy": acc}])], ignore_index=True)
            df_op_sets = pd.DataFrame({"predicted":y_predicted, "label":y_label})
            df_op_sets.index.name = "sample_id"
            df_op_sets.to_csv("operational_samples/"+path+"/op_sample_set_"+str(i)+".csv")
        # Save to CSV
        df.to_csv("operational_samples/"+path+"/results.csv", index=False)

    # T3: il seed finisce nell'output, non solo nel codice
    with open("operational_samples/seed_info_evaluate_after_training_csv.json", "w") as f:
        json.dump({"script": "evaluate_after_training_csv.py", "seed": SEED}, f, indent=2)
    
