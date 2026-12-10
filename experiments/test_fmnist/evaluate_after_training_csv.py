import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# --- T3: seed fissato e registrato (era senza seed, uno dei punti
# individuati in V6). Overridable via RUN_SEED per lo sweep multi-seed. -----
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
    """Build a dataset of size `total_size` with specific class label percentages."""
    print(sum(label_percentages.values()))
    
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
    list = ["uniform","random","unbalanced_0to4","unbalanced_5to9"]
    for dist in list:
        df_op = pd.read_csv("operational_set.csv", index_col="sample_id")
        print(df_op)
        if(dist == "uniform"):
            percentages = { #N=1000 (total number of samples in the test set per class)
            0: 0.1, # 0.7269999980926514 # 10% of label 0
            1: 0.1, # 0.8130000233650208 # 10% of label 1
            2: 0.1, # 0.6010000109672546
            3: 0.1, # 0.5299999713897705
            4: 0.1, # 0.6359999775886536
            5: 0.1, # 0.7200000286102295
            6: 0.1, # 0.796999990940094
            7: 0.1, # 0.75
            8: 0.1, # 0.8180000185966492
            9: 0.1, # 0.8510000109672546 # must sum to 1.0
            }
        elif(dist == "random"):
            #percentages = generate_random_class_distribution(10)
            percentages = {0: 0.05, 1: 0.01, 2: 0.23, 3: 0.05, 4: 0.18, 5: 0.05, 6: 0.08, 7: 0.05, 8: 0.20, 9: 0.10}
        elif(dist == "unbalanced_0to4"):
            percentages = { #N=1000 (total number of samples in the test set per class)
            0: 0.19, # 0.7269999980926514 # 10% of label 0
            1: 0.19, # 0.8130000233650208 # 10% of label 1
            2: 0.19, # 0.6010000109672546
            3: 0.19, # 0.5299999713897705
            4: 0.19, # 0.6359999775886536
            5: 0.01, # 0.7200000286102295
            6: 0.01, # 0.796999990940094
            7: 0.01, # 0.75
            8: 0.01, # 0.8180000185966492
            9: 0.01, # 0.8510000109672546 # must sum to 1.0
            }
        else:
            percentages = { #N=1000 (total number of samples in the test set per class)
            0: 0.01, # 0.7269999980926514 # 10% of label 0
            1: 0.01, # 0.8130000233650208 # 10% of label 1
            2: 0.01, # 0.6010000109672546
            3: 0.01, # 0.5299999713897705
            4: 0.01, # 0.6359999775886536
            5: 0.19, # 0.7200000286102295
            6: 0.19, # 0.796999990940094
            7: 0.19, # 0.75
            8: 0.19, # 0.8180000185966492
            9: 0.19, # 0.8510000109672546 # must sum to 1.0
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

    with open("operational_samples/seed_info_evaluate_after_training_csv.json", "w") as f:
        json.dump({"script": "evaluate_after_training_csv.py", "seed": SEED}, f, indent=2)
