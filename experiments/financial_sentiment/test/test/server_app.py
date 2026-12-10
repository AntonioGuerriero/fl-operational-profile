"""test: A Flower / TensorFlow app."""

from typing import List, Tuple

from flwr.common import Context, Metrics, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server import Server
from flwr.server.client_manager import SimpleClientManager
from flwr.common.logger import log
from logging import ERROR
from flwr.common import EvaluateRes
from config import MAX_LEN, NUM_WORDS, EMBEDDING_DIMS

from test.task import load_model

import csv
import os
import numpy as np

class LoggingFedAvg(FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_parameters = None

    def aggregate_fit(self, rnd, results, failures):
        result = super().aggregate_fit(rnd, results, failures)
        if result is not None:
            self.final_parameters = result[0]
            self._save_final_model_weights(rnd, result[0])
        return result

    def _save_final_model_weights(self, rnd, parameters):
        from flwr.common import parameters_to_ndarrays
        weights = parameters_to_ndarrays(parameters)

        save_dir = "saved_model"+"/round"+str(rnd)
        os.makedirs(save_dir, exist_ok=True)

        for i, w in enumerate(weights):
            np.save(os.path.join(save_dir, f"weight_{i}.npy"), w)

        print(f"\n Final global model weights saved to '{save_dir}/'")
        
    def aggregate_evaluate(self, rnd, results, failures):
        print(f"\n[Round {rnd}] Client evaluation metrics:")
        for client_proxy, evaluate_res in results:
            cid = client_proxy.cid
            accuracy = evaluate_res.metrics.get("accuracy") if evaluate_res.metrics else None
            loss = evaluate_res.loss

            if accuracy is not None:
                print(f"  Client {cid}: Accuracy = {accuracy:.4f}, Loss = {loss:.4f}")
            else:
                print(f"  Client {cid}: Loss = {loss:.4f} (no accuracy reported)")

        return super().aggregate_evaluate(rnd, results, failures)

# --- Valutazione federata aggregata per round, su file (non solo a console) ------------------
# La History che Flower restituisce a fine run contiene la media pesata (weighted_average, pesi =
# num_examples dei client) dell'accuratezza di valutazione distribuita, round per round. Qui viene
# scritta in fed_eval_metrics.csv (nella cartella di lancio, come saved_model/): dataset, seed,
# round, metric, value, n_examples, source. Nessun effetto su addestramento o aggregazione.
DATASET_NAME = "FinancialSentiment"
FED_EVAL_CSV = "fed_eval_metrics.csv"


def write_fed_eval_csv(history, path=FED_EVAL_CSV):
    seed = os.environ.get("RUN_SEED", "42")
    n_by_round = dict(history.metrics_distributed.get("num_examples", []))
    rows = []
    for metric, series in history.metrics_distributed.items():
        if metric != "num_examples":
            rows += [(DATASET_NAME, seed, rnd, metric, value, n_by_round.get(rnd, "")) for rnd, value in series]
    rows += [(DATASET_NAME, seed, rnd, "loss", value, n_by_round.get(rnd, "")) for rnd, value in history.losses_distributed]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seed", "round", "metric", "value", "n_examples", "source"])
        w.writerows(row + ("run",) for row in rows)


class HistoryServer(Server):
    def fit(self, num_rounds, timeout):
        history, elapsed = super().fit(num_rounds, timeout)
        try:
            write_fed_eval_csv(history)
        except Exception as exc:  # pesi gia' salvati a ogni round: un errore sul CSV non deve perdere la run
            log(ERROR, "fed_eval_metrics.csv NON scritto: %r", exc)
        return history, elapsed


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    # Aggregate and return custom metric (weighted average)
    return {"accuracy": sum(accuracies) / sum(examples), "num_examples": sum(examples)}

def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]

    # Get parameters to initialize global model
    model = load_model()
    model.build(input_shape=(None, MAX_LEN)) # MAX_LEN
    parameters = ndarrays_to_parameters(model.get_weights())

    # Define strategy
    strategy = LoggingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_available_clients=3,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    config = ServerConfig(num_rounds=num_rounds)

    

    server = HistoryServer(client_manager=SimpleClientManager(), strategy=strategy)
    return ServerAppComponents(server=server, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)



# """test: A Flower / TensorFlow app."""

# from flwr.common import Context, ndarrays_to_parameters
# from flwr.server import ServerApp, ServerAppComponents, ServerConfig
# from flwr.server.strategy import FedAvg

# from test.task import load_model


# def server_fn(context: Context):
#     # Read from config
#     num_rounds = context.run_config["num-server-rounds"]

#     # Get parameters to initialize global model
#     parameters = ndarrays_to_parameters(load_model().get_weights())

#     # Define strategy
#     strategy = strategy = FedAvg(
#         fraction_fit=1.0,
#         fraction_evaluate=1.0,
#         min_available_clients=3,
#         initial_parameters=parameters,
#     )
#     config = ServerConfig(num_rounds=num_rounds)

#     return ServerAppComponents(strategy=strategy, config=config)

# # Create ServerApp
# app = ServerApp(server_fn=server_fn)
