import json
import pandas as pd
from test.task import load_model, load_data_test
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import numpy as np

# --- W3: controllo di sanita' sul modello di partenza ----------------------
# Soglie scelte sui 5 seed del multi-seed sweep (nessun run degenere
# osservato per questo dataset, ma la classe maggioritaria del test set
# naturale copre l'83.8% degli esempi: un modello collassato che predicesse
# sempre quella classe otterrebbe ~0.84 di accuratezza COMPLESSIVA, PIU' ALTA
# di ogni run sano osservato (0.64-0.71) - la sola soglia sull'accuratezza
# complessiva non basterebbe a intercettare questo scenario, da qui il
# controllo aggiuntivo sull'accuratezza minima per classe.
#   - MIN_TEST_ACC=0.40: sotto il minimo sano osservato (0.640), sopra il
#     caso puramente casuale (1/3=0.333); pensato per intercettare un
#     fallimento totale del training, non un collasso sulla classe
#     maggioritaria (per quello serve il controllo per-classe sotto).
#   - MIN_PER_CLASS_ACC=0.15: il minimo per-classe osservato sui 5 run sani
#     e' 0.611; un collasso sulla classe maggioritaria porterebbe le altre
#     due classi vicino a 0.0. 0.15 lascia ampio margine sotto il range sano
#     mentre cattura il caso "una classe non e' mai stata prevista".
DATASET_NAME = "FinancialSentiment"
MIN_TEST_ACC = 0.40
MIN_PER_CLASS_ACC = 0.15


def run_sanity_check(overall_acc, per_class_acc_series):
    degenerate_overall = overall_acc < MIN_TEST_ACC
    min_per_class = float(per_class_acc_series.min())
    degenerate_per_class = min_per_class < MIN_PER_CLASS_ACC
    degenerate = degenerate_overall or degenerate_per_class

    report = {
        "dataset": DATASET_NAME,
        "test_accuracy": float(overall_acc),
        "min_test_accuracy_threshold": MIN_TEST_ACC,
        "per_class_accuracy_min": min_per_class,
        "min_per_class_accuracy_threshold": MIN_PER_CLASS_ACC,
        "degenerate_overall_accuracy": bool(degenerate_overall),
        "degenerate_per_class_accuracy": bool(degenerate_per_class),
        "degenerate": bool(degenerate),
    }
    with open("sanity_check.json", "w") as f:
        json.dump(report, f, indent=2)

    if degenerate:
        print("\n" + "!" * 70)
        print(f"!!! ATTENZIONE: RUN DEGENERE RILEVATO ({DATASET_NAME}) !!!")
        print(f"!!! accuratezza test = {overall_acc:.4f} (soglia minima {MIN_TEST_ACC})")
        print(f"!!! accuratezza minima per classe = {min_per_class:.4f} (soglia minima {MIN_PER_CLASS_ACC})")
        print("!!! Il modello sembra collassato (non ha imparato una o piu' classi),")
        print("!!! anche se l'accuratezza complessiva puo' apparire ragionevole su")
        print("!!! questo dataset a causa della classe maggioritaria dominante.")
        print("!!! test_set.csv/operational_set.csv vengono comunque salvati per")
        print("!!! diagnosi, ma vanno esclusi da qualunque aggregazione statistica.")
        print("!!! Vedi sanity_check.json per i dettagli.")
        print("!" * 70 + "\n")
    else:
        print(f"[sanity_check] OK: accuratezza test={overall_acc:.4f} (>= {MIN_TEST_ACC}), "
              f"min per-classe={min_per_class:.4f} (>= {MIN_PER_CLASS_ACC})")
    return report

def load_final_weights():
    weight_dir = "saved_model/round5"
    files = sorted(os.listdir(weight_dir), key=lambda f: int(f.split("_")[1].split(".")[0]))
    return [np.load(os.path.join(weight_dir, f)) for f in files]

def compute_accuracy(df):
    # Safety check
    if 'actual' not in df.columns or 'predicted' not in df.columns:
        raise ValueError("CSV must contain 'actual' and 'predicted' columns.")

    accuracy = accuracy_score(df['actual'], df['predicted'])
    return accuracy

weights = load_final_weights()
model = load_model()
model.build(input_shape=(None, 20))
model.set_weights(weights)

x,y = load_data_test()

x_test, x_operational, y_test, y_operational = train_test_split(x, y, train_size=1000, random_state=42)

print(x_test.shape)
print(y_test.shape)
print(x_operational.shape)
print(y_operational.shape)

loss, acc = model.evaluate(x_test, y_test)
print(acc)

y_test_pred = model.predict(x_test)
y_test_pred_labels = np.argmax(y_test_pred, axis=1)

df_test = pd.DataFrame({
    "actual": y_test,
    "predicted": y_test_pred_labels
})
df_test.index.name = "sample_id"
df_test.to_csv("test_set.csv")

per_class_accuracy = (
    df_test.groupby("actual")
    .apply(lambda g: (g["actual"] == g["predicted"]).mean())
    .rename("accuracy")
)

print("Per-class accuracy:")
print(per_class_accuracy)
per_class_accuracy.to_csv("per_class_accuracy.csv", index=False)

run_sanity_check(acc, per_class_accuracy)

loss, acc = model.evaluate(x_operational, y_operational, verbose=0)
print(acc)

y_operational_pred = model.predict(x_operational)
y_operational_pred_labels = np.argmax(y_operational_pred, axis=1)

df_operational = pd.DataFrame({
    "actual": y_operational,
    "predicted": y_operational_pred_labels
})
df_operational.index.name = "sample_id"
df_operational.to_csv("operational_set.csv")

print(compute_accuracy(df_test))
print(compute_accuracy(df_operational))