import json
import os

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# --- T3: seed fissato e registrato (era senza seed, uno dei punti
# individuati in V6). Overridable via RUN_SEED per lo sweep multi-seed. -----
SEED = int(os.environ.get("RUN_SEED", "42"))
np.random.seed(SEED)
with open("seed_info_profiles_evaluation.json", "w") as _f:
    json.dump({"script": "profiles_evaluation.py", "seed": SEED}, _f, indent=2)

# import warnings
# warnings.filterwarnings("ignore", category=DeprecationWarning)
# warnings.filterwarnings("ignore", category=FutureWarning)

def sample_according_op(predicted, actual, total_size, label_percentages):
    """Build a dataset of size `total_size` with specific class label percentages."""
    assert abs(sum(label_percentages.values) - 1.0) < 1e-6, "Percentages must sum to 1.0"

    x_custom, y_custom = [], []

    for label, pct in label_percentages.items():
        num_samples = int(total_size * pct)
        # sampling according predicted labels
        label_indices = np.where(predicted == label)[0]

        if len(label_indices) < num_samples:
            raise ValueError(f"Not enough samples for label {label}: requested {num_samples}, available {len(label_indices)}")

        chosen_indices = np.random.choice(label_indices, size=num_samples, replace=False)
        x_custom.append(predicted[chosen_indices])
        y_custom.append(actual[chosen_indices])

    x_final = np.concatenate(x_custom, axis=0)
    y_final = np.concatenate(y_custom, axis=0)

    # Shuffle the combined dataset
    indices = np.arange(len(x_final))
    np.random.shuffle(indices)
    return x_final[indices], y_final[indices]

df_test = pd.read_csv("../test_set.csv",index_col="sample_id")
#COMPUTE PER CLASS ACCURACY ON THE TEST SET DATA
per_class_accuracy_test = pd.Series(
        pd.DataFrame({"predicted":df_test["predicted"],"actual":df_test["actual"]}).groupby("actual")
        .apply(lambda g: (g["actual"] == g["predicted"]).mean())
        .rename("accuracy")
    )

df_log = pd.DataFrame(columns = ["true_acc", "acc_1", "acc_2", "acc_3", "ED_1", "ED_2", "ED_3"])
sample_size = 50
classes = 7

list = ["uniform","random","unbalanced_0to3","unbalanced_3to6"]
for folder in list:
    df_log = pd.DataFrame()    
    for i in range(0, 30):
        #COMPUTATION OF THE TRUE OPERATIONAL PROFILE AND OF THE TRUE OPERATIONAL ACCURACY
        df = pd.read_csv(folder+"/op_sample_set_"+str(i)+".csv",index_col="sample_id")
        true_profile = df.value_counts("label",normalize=True).sort_index()
        num_classes = true_profile.shape[0]
        # print(num_classes)
        print("TRUE PROFILE:")
        print(true_profile)
        t_acc = accuracy_score(df["label"], df["predicted"])
        print(f"True operational accuracy = {t_acc}")

        print("*****First method*****")
        #COMPUTATION OF THE OP USING PREDICTED LABELS (I)
        estimated_profile = df.value_counts("predicted",normalize=True).sort_index()
        # print("ESTIMATED PROFILE:")
        # print(estimated_profile)
        if estimated_profile.shape[0] < num_classes:
            # print("***FIXING***")
            estimated_profile = estimated_profile.reindex(range(num_classes), fill_value=0.0)

        #SAMPLING n SAMPLES ACCORDING TO OP
        sampled_predicted, sampled_label = sample_according_op(df["predicted"], df["label"], sample_size, estimated_profile)
        #MANUAL LABELING IS SIMULATED
        acc = accuracy_score(sampled_label, sampled_predicted)
        print(f"Estimated accuracy #1 = {acc}")

        # Euclidean distance
        euclidean = np.linalg.norm(true_profile.values - estimated_profile.values)
        print("Euclidean distance:", euclidean)

        print("*****Second method*****")
        #SAMPLING RANDOM SAMPLES
        df_sampled = df.sample(n=sample_size, replace = False)
        # print(df_sampled.shape)

        #MANUAL LABELING IS SIMULATED
        #COMPUTATION OF OP BASED ON ACTUAL LABELS (II)
        estimate_profile_2 = pd.Series(df_sampled["label"]).value_counts(normalize=True).sort_index()
        # print(estimate_profile_2)
        if estimate_profile_2.shape[0] < num_classes:
            # print("***FIXING***")
            estimate_profile_2 = estimate_profile_2.reindex(range(num_classes), fill_value=0.0)
            # print(estimate_profile_2)

        print("ESTIMATED PROFILE:")
        print(estimate_profile_2)

        #COMPUTATION OF THE PER CLASS ACCURACY
        per_class_accuracy = pd.Series(
            pd.DataFrame({"predicted":df_sampled["predicted"],"label":df_sampled["label"]}).groupby("label")
            .apply(lambda g: (g["label"] == g["predicted"]).mean())
            .rename("accuracy")
        )
        # print(per_class_accuracy)

        acc_2 = (estimate_profile_2 * per_class_accuracy).sum()
        print(f"Estimated accuracy #2 = {acc_2}")
        euclidean_2 = np.linalg.norm(true_profile.values - estimate_profile_2.values)
        print("Euclidean distance:", euclidean)

        print("*****Third method*****")
        #COMPUTE THE OPERATIONAL PROFILE BASED ON PREDICTED LABELS
        estimate_profile_3 = pd.Series(df["predicted"]).value_counts(normalize=True).sort_index()
        # print("ESTIMATED PROFILE:")
        # print(estimate_profile_3)
        if estimate_profile_3.shape[0] < num_classes:
            # print("***FIXING***")
            estimate_profile_3 = estimate_profile_3.reindex(range(num_classes), fill_value=0.0)
        
        #USE PER CLASS ACCURACY COMPUTED ON THE TEST SET TO ESTIMATE THE TRUE ACCURACY
        acc_3 = (estimate_profile_3 * per_class_accuracy_test).sum()
        print(f"Estimated accuracy #3 = {acc_3}")
        euclidean_3 = np.linalg.norm(true_profile.values - estimate_profile_3.values)
        print("Euclidean distance:", euclidean)

        df_log = pd.concat([df_log, pd.DataFrame([{"true_acc":t_acc, "acc_1":acc, "acc_2":acc_2, "acc_3":acc_3, "ED_1":euclidean, "ED_2":euclidean_2, "ED_3":euclidean_3}])], ignore_index=True)

    print(df_log)
    df_log.to_csv("results_"+folder+"_sample_size_"+str(sample_size)+".csv", index=False)