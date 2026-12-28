"""The node's Flower client for one Federated Learning job (FR-095 to FR-097)."""

import json
from pathlib import Path

import grpc
import numpy as np
from flwr.client import NumPyClient, start_client
from flwr.common import Scalar

from common.own_model import package_of
from common.worker import JobFailed, Worker, run
from node_agent.vault import load_working_copy
from training.catalog import SPLIT_SEED
from training.data import UnreadableDataset, split
from training.engine import Trainer
from training.package import Package

JOIN_SECONDS = 60
Parameters = list[np.ndarray]


class NodeClient(NumPyClient):
    """Trains on the local data. Only parameters, counts and losses leave the node."""

    def __init__(self, order: dict, own: Package | None) -> None:
        examples = load_working_copy(order)
        training, validation = split(examples)
        self._order = order
        self._trainer = Trainer(
            order["templateId"], examples.label_names(), order["hyperparameters"], own
        )
        self._training = self._trainer.encode(training)
        self._validation = self._trainer.encode(validation)

    def get_properties(self, config: dict[str, Scalar]) -> dict[str, Scalar]:
        """Lets the server check who joins: the token was signed by the backend."""
        return {"jobToken": self._order["jobToken"]}

    def fit(
        self, parameters: Parameters, config: dict[str, Scalar]
    ) -> tuple[Parameters, int, dict[str, Scalar]]:
        self._trainer.load(parameters)
        epochs = int(self._order["hyperparameters"]["localEpochs"])
        loss = self._trainer.train(self._training, epochs, SPLIT_SEED + int(config["round"]))
        return self._trainer.parameters(), len(self._training), {"trainingLoss": loss}

    def evaluate(
        self, parameters: Parameters, config: dict[str, Scalar]
    ) -> tuple[float, int, dict[str, Scalar]]:
        self._trainer.load(parameters)
        score = self._trainer.score(self._validation)
        counts = [
            score.counts.true_positives,
            score.counts.false_positives,
            score.counts.false_negatives,
        ]
        return score.loss, score.examples, {"counts": json.dumps(counts)}


def wait_for_server(address: str, certificates: bytes | None, seconds: float) -> None:
    """Flower gives up at the first refused connection, and the server may start after the node."""
    options = [("grpc.max_reconnect_backoff_ms", 2_000)]
    channel = (
        grpc.secure_channel(address, grpc.ssl_channel_credentials(certificates), options)
        if certificates
        else grpc.insecure_channel(address, options)
    )
    with channel:
        try:
            grpc.channel_ready_future(channel).result(timeout=seconds)
        except grpc.FutureTimeoutError as error:
            raise JobFailed("the aggregation server could not be reached") from error


def work(worker: Worker) -> None:
    order = worker.order
    try:
        client = NodeClient(order, package_of(worker.private))
    except (UnreadableDataset, OSError) as error:
        raise JobFailed("the dataset could not be read", dataset_unavailable=True) from error
    certificates = Path(order["caFile"]).read_bytes() if order["caFile"] else None
    wait_for_server(order["aggregationServer"], certificates, JOIN_SECONDS)
    start_client(
        server_address=order["aggregationServer"],
        client=client.to_client(),
        insecure=certificates is None,
        root_certificates=certificates,
    )
    worker.report("completed", result={})


if __name__ == "__main__":
    run(work)
