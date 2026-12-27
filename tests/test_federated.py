"""Real Federated Learning: three nodes, each in processes of its own, and one server."""

import os
import signal
import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import grpc
import numpy as np
import pytest
from fastapi.testclient import TestClient

from aggregation.app import create_app
from aggregation.config import AggregationSettings
from common.worker import JobFailed
from evaluator.app import create_app as create_evaluator
from evaluator.config import EvaluatorSettings
from node_agent.fl_worker import wait_for_server
from tests.conftest import Backend, Node, free_port, wait_until
from tests.samples import csv_file
from tests.test_node_agent import _processes_with
from training.engine import Trainer
from training.model_file import read_model

req = pytest.mark.req
pytestmark = pytest.mark.training
MakeNode = Callable[..., Node]
KEY = "service-key-for-tests"
SETTINGS = {"rounds": 3, "localEpochs": 2, "learningRate": 0.01, "batchSize": 32}
LABELS = ["business", "health", "politics", "sports"]


class Federation:
    """Plays the backend's part in an FL job."""

    def __init__(self, folder: Path, backend: Backend, nodes: list[Node]) -> None:
        self.nodes, self._backend = nodes, backend
        self.address = f"127.0.0.1:{free_port()}"
        settings = AggregationSettings(
            _env_file=None,
            aggregation_key=KEY,
            backend_public_key_file=backend.public_key_file,
            flower_address=self.address,
            result_dir=folder / "aggregation",
        )
        self.folder = settings.result_dir
        self.server = TestClient(create_app(settings), headers={"X-Service-Key": KEY})
        self.job_id = str(uuid.uuid4())
        self.requests: list[str] = []

    def start(self, settings: dict[str, float], template: str = "text-embedding-bag") -> None:
        body = {
            "jobId": self.job_id,
            "rounds": settings["rounds"],
            "clients": len(self.nodes),
            "roundTimeoutSeconds": 60,
            "templateId": template,
            "hyperparameters": settings,
            "labelNames": LABELS,
        }
        assert self.server.post("/jobs", json=body).status_code == 202
        assert self.server.post("/jobs", json=body).status_code == 202
        for node in self.nodes:
            order = self._backend.order(node.id, settings, jobId=self.job_id, templateId=template)
            order["aggregationServer"] = self.address
            assert node.client.post("/fl/clients", json=order).status_code == 202
            self.requests.append(order["requestId"])
        begin = {"requestIds": self.requests}
        assert self.server.post(f"/jobs/{self.job_id}/begin", json=begin).status_code == 200

    def status(self) -> dict[str, Any]:
        return self.server.get(f"/jobs/{self.job_id}").json()

    def finished(self) -> dict[str, Any]:
        return wait_until(self.status, lambda s: s["state"] != "Running", 180)


@pytest.fixture
def federation(tmp_path: Path, backend: Backend, make_node: MakeNode) -> Iterator[Federation]:
    counts = (80, 120, 200)
    nodes = [make_node(csv_file(count, seed)) for seed, count in enumerate(counts, 1)]
    made = Federation(tmp_path, backend, nodes)
    with made.server:
        yield made


@req(
    "FR-094", "FR-095", "FR-096a", "FR-096b", "FR-097a", "FR-097b", "FR-098", "FR-100", "FR-101",
    "FR-105", "FR-106", "SI-4", "CI-4", "CI-5", "DC-6", "INV-06",
)  # fmt: skip
def test_three_nodes_train_one_model_and_it_is_compared(
    federation: Federation, tmp_path: Path
) -> None:
    federation.start(SETTINGS)
    status = federation.finished()
    assert status["state"] == "Completed", status
    assert status["currentRound"] == 3 and status["safeguards"] == "None"
    model = federation.server.get(f"/jobs/{federation.job_id}/model").content
    size = sum(value.nbytes for value in read_model(model)[1].values())
    for number, item in enumerate(status["metrics"], 1):
        assert item["round"] == number
        assert item["respondingRequests"] == sorted(federation.requests)
        assert item["exampleCount"] == 16 + 24 + 40
        # Three nodes receive the model for training and for scoring, and send it back once.
        assert item["bytesSent"] == pytest.approx(6 * size, rel=0.01)
        assert item["bytesReceived"] == pytest.approx(3 * size, rel=0.01)
    result = status["result"]
    assert result["trainingExamples"] == 64 + 96 + 160 and result["accuracy"] > 0.8
    assert result["communicationBytes"] == pytest.approx(27 * size, rel=0.01)
    # Only the averaged model is kept, never the updates of a node.
    kept = {path.name for path in (federation.folder / federation.job_id).iterdir()}
    assert kept == {"order.json", "begin.json", "events.jsonl", "process.log", "model.npz"}
    for node in federation.nodes:
        assert node.finished(federation.job_id)["state"] == "Completed"
        assert node.work_files() == []

    data = tmp_path / "evaluation"
    data.mkdir()
    (data / "train.csv").write_bytes(csv_file(400, 1))
    (data / "test.csv").write_bytes(csv_file(120, 99))
    (data / "dataset.json").write_text('{"name": "Synthetic"}')
    settings = EvaluatorSettings(
        _env_file=None,
        evaluator_key=KEY,
        evaluation_data_dir=data,
        evaluation_result_dir=tmp_path / "runs",
    )
    order = {
        "evaluationId": str(uuid.uuid4()),
        "templateId": "text-embedding-bag",
        "hyperparameters": SETTINGS,
        "labelNames": LABELS,
        "trainingExamples": result["trainingExamples"],
    }
    path = f"/evaluations/{order['evaluationId']}"
    with TestClient(create_evaluator(settings), headers={"X-Service-Key": KEY}) as evaluator:
        assert evaluator.post("/evaluations", json=order).status_code == 409
        assert evaluator.put(f"{path}/model", content=model).status_code == 200
        assert evaluator.post("/evaluations", json=order).status_code == 202
        compared = wait_until(lambda: evaluator.get(path).json(), lambda s: s["state"] != "Running")
    assert compared["state"] == "Completed", compared
    scores = compared["result"]
    assert scores["testExamples"] == 120 and scores["trainingExamples"] == 320
    assert scores["federated"]["accuracy"] > 0.8 and scores["baseline"]["accuracy"] > 0.8
    assert 0 < scores["baseline"]["communicationBytes"] < len(csv_file(400, 1))


SLOW = SETTINGS | {"rounds": 10, "localEpochs": 5, "batchSize": 8}


def _wait_for_round(federation: Federation) -> None:
    wait_until(federation.status, lambda s: s["metrics"] or s["state"] != "Running", 180)


def _kill(node: Node) -> None:
    for process in _processes_with(str(node.settings.result_dir)):
        os.kill(process, signal.SIGKILL)


@req("FR-099", "FR-098")
def test_a_job_continues_without_one_node_and_fails_without_two(
    federation: Federation,
) -> None:
    federation.start(SLOW, "text-cnn")
    _wait_for_round(federation)
    _kill(federation.nodes[0])
    left = sorted(federation.requests[1:])
    wait_until(
        federation.status,
        lambda s: s["metrics"][-1]["respondingRequests"] == left or s["state"] != "Running",
        60,
    )
    assert federation.status()["state"] == "Running"
    _kill(federation.nodes[1])
    status = federation.finished()
    assert status["state"] == "Failed" and status["result"] is None
    assert "fewer than 2 nodes" in status["failureReason"]
    for request_id in federation.requests[:2]:
        assert request_id in status["failureReason"]
    assert federation.requests[2] not in status["failureReason"]
    assert federation.server.get(f"/jobs/{federation.job_id}/model").status_code == 409


@req("FR-083b", "FR-092")
def test_cancelling_stops_the_server_and_every_node(federation: Federation) -> None:
    federation.start(SLOW, "text-cnn")
    _wait_for_round(federation)
    federation.server.post(f"/jobs/{federation.job_id}/cancel")
    for node in federation.nodes:
        node.client.post(f"/jobs/{federation.job_id}/cancel")
        # The client may already have ended because its server is gone.
        assert node.finished(federation.job_id, 15)["state"] in ("Cancelled", "Failed")
        assert node.work_files() == []
    assert federation.status()["state"] == "Cancelled"
    assert not _processes_with(federation.job_id)


@req("FR-095")
def test_a_client_without_a_genuine_token_is_not_used(
    federation: Federation, backend: Backend
) -> None:
    """One accepted node is replaced by a client that has a token for another job."""
    original = backend.order
    first = federation.nodes[0].id

    def order(node_id: str, *values: Any, **changes: Any) -> dict[str, Any]:
        if node_id == first:
            changes["jobId"] = str(uuid.uuid4())
        return original(node_id, *values, **changes)

    backend.order = order  # type: ignore[method-assign]
    try:
        federation.start(SETTINGS)
    finally:
        del backend.order
    status = federation.finished()
    assert status["state"] == "Completed"
    assert status["metrics"][0]["respondingRequests"] == sorted(federation.requests[1:])


@req("FR-096b", "DC-6")
def test_averaging_is_weighted_by_example_count() -> None:
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

    from aggregation.strategy import ProvenanceFedAvg

    class Client:
        def __init__(self, cid: str) -> None:
            self.cid = cid

    strategy = ProvenanceFedAvg([np.zeros(2)], lambda _: [], lambda _: None, print)
    strategy._requests = {"a": "a", "b": "b"}
    answers = [
        (Client(cid), FitRes(Status(Code.OK, ""), ndarrays_to_parameters([value]), count, {}))
        for cid, value, count in (("a", np.array([1.0, 0]), 10), ("b", np.array([4.0, 3]), 20))
    ]
    averaged, _ = strategy.aggregate_fit(1, answers, [])
    assert np.allclose(parameters_to_ndarrays(averaged)[0], [3.0, 2.0])


@req("FR-095")
def test_a_node_waits_for_a_server_that_starts_later() -> None:
    address = f"127.0.0.1:{free_port()}"
    server = grpc.server(ThreadPoolExecutor(1))
    later = threading.Timer(1.5, lambda: (server.add_insecure_port(address), server.start()))
    later.start()
    try:
        wait_for_server(address, None, 20)
    finally:
        later.join()
        server.stop(None)


def test_a_node_reports_a_server_that_never_starts() -> None:
    with pytest.raises(JobFailed, match="could not be reached"):
        wait_for_server(f"127.0.0.1:{free_port()}", None, 1)


def test_the_initial_model_is_the_same_everywhere() -> None:
    first, second = (Trainer("text-cnn", LABELS, SETTINGS).parameters() for _ in range(2))
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
