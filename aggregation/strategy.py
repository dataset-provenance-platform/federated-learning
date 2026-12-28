"""Federated Averaging with the platform's rules about clients (FR-096 to FR-100).

Flower's own averaging is used. This class decides who takes part, names the clients that do
not answer, and measures each round. Client updates exist only as arguments of
`aggregate_fit`: they are never written to a file, a log or an event.
"""

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    GetPropertiesIns,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from common.worker import JobFailed, check_stable
from training.catalog import SPLIT_SEED
from training.metrics import Counts

MINIMUM_UPDATES = 2
Failures = list[Any]


@dataclass
class Round:
    """What one round sent, received and measured."""

    number: int
    started: float
    responding: list[str] = field(default_factory=list)
    training_examples: int = 0
    bytes_sent: int = 0
    bytes_received: int = 0


def size(parameters: Parameters) -> int:
    """Bytes of the serialized model parameters."""
    return sum(len(tensor) for tensor in parameters.tensors)


class ProvenanceFedAvg(FedAvg):
    def __init__(
        self,
        initial: list[Any],
        wait_for_clients: Callable[[ClientManager], list[str]],
        identify: Callable[[str], str | None],
        report: Callable[..., None],
    ) -> None:
        super().__init__(initial_parameters=ndarrays_to_parameters(initial))
        self._wait_for_clients = wait_for_clients
        self._identify = identify
        self._report = report
        self._expected: list[str] = []
        self._requests: dict[str, str] = {}
        self._round = Round(0, 0)
        self._started = 0.0
        self._total_bytes = 0
        self.model: Parameters | None = None
        self.result: dict[str, Any] = {}

    # Joining

    def initialize_parameters(self, client_manager: ClientManager) -> Parameters | None:
        self._expected = self._wait_for_clients(client_manager)
        for cid, client in list(client_manager.all().items()):
            request_id = self._request_of(client)
            if request_id in self._expected and request_id not in self._requests.values():
                self._requests[cid] = request_id
        self._started = time.perf_counter()
        return super().initialize_parameters(client_manager)

    def _request_of(self, client: ClientProxy) -> str | None:
        """The request a client works for, proven by its job token (FR-095)."""
        try:
            answer = client.get_properties(GetPropertiesIns({}), timeout=30, group_id=0)
        except Exception:
            return None  # The client left. It is named later as not responding.
        return self._identify(str(answer.properties.get("jobToken", "")))

    def _clients(self, manager: ClientManager) -> list[ClientProxy]:
        return [client for cid, client in manager.all().items() if cid in self._requests]

    def _missing(self, present: Iterable[str]) -> str:
        missing = sorted(set(self._expected) - set(present))
        return f"; no answer from {', '.join(missing)}" if missing else ""

    # Training

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> list[tuple[ClientProxy, FitIns]]:
        clients = self._clients(client_manager)
        self._round = Round(server_round, time.perf_counter())
        if len(clients) < MINIMUM_UPDATES:
            self._too_few([self._requests[client.cid] for client in clients])
        self._round.bytes_sent += size(parameters) * len(clients)
        return [(client, FitIns(parameters, {"round": server_round})) for client in clients]

    def aggregate_fit(
        self, server_round: int, results: list[tuple[ClientProxy, FitRes]], failures: Failures
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        current = self._round
        current.responding = sorted(self._requests[client.cid] for client, _ in results)
        if len(results) < MINIMUM_UPDATES:
            self._too_few(current.responding)
        for _, answer in results:
            check_stable(float(answer.metrics.get("trainingLoss", 0)))
        current.training_examples = sum(answer.num_examples for _, answer in results)
        current.bytes_received += sum(size(answer.parameters) for _, answer in results)
        # Averages the parameters, weighted by the example count of each client.
        self.model, metrics = super().aggregate_fit(server_round, results, failures)
        return self.model, metrics

    def _too_few(self, responding: list[str]) -> None:
        raise JobFailed(
            f"fewer than {MINIMUM_UPDATES} nodes returned an update in round "
            f"{self._round.number}{self._missing(responding)}"
        )

    # Scoring

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> list[tuple[ClientProxy, EvaluateIns]]:
        clients = self._clients(client_manager)
        self._round.bytes_sent += size(parameters) * len(clients)
        return [(client, EvaluateIns(parameters, {})) for client in clients]

    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, EvaluateRes]],
        failures: Failures,
    ) -> tuple[float | None, dict[str, Scalar]]:
        if not results:
            raise JobFailed(f"no node scored the model in round {server_round}{self._missing([])}")
        examples = sum(answer.num_examples for _, answer in results)
        counts = Counts.total(
            Counts(*json.loads(str(answer.metrics["counts"]))) for _, answer in results
        )
        loss = sum(answer.loss * answer.num_examples for _, answer in results) / examples
        check_stable(loss)
        scores = {"accuracy": counts.accuracy, "macroF1": counts.macro_f1, "loss": loss}
        current = self._round
        self._total_bytes += current.bytes_sent + current.bytes_received
        self._report(
            "metrics",
            round=server_round,
            respondingRequests=current.responding,
            exampleCount=examples,
            durationSeconds=round(time.perf_counter() - current.started, 3),
            bytesSent=current.bytes_sent,
            bytesReceived=current.bytes_received,
            **scores,
        )
        self.result = scores | {
            "trainingSeconds": round(time.perf_counter() - self._started, 3),
            "trainingExamples": current.training_examples,
            "validationExamples": examples,
            "splitSeed": SPLIT_SEED,
            "communicationBytes": self._total_bytes,
        }
        return loss, {}
