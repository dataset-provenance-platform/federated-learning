import io
import json
import os
import signal
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from node_agent.app import create_app
from node_agent.chain import ChainUnavailable
from tests.conftest import C2D, HANDLE, Backend, Node, pem, wait_until
from tests.samples import TOPICS, csv_file
from training.model_file import read_model

req = pytest.mark.req
MakeNode = Callable[..., Node]
LONG = {"epochs": 20, "learningRate": 0.001, "batchSize": 8}


def log_of(node: Node) -> list[dict]:
    path = node.settings.job_log_file
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@req("SI-6", "CI-3", "FR-020")
def test_the_node_lists_facts_only_to_the_backend(make_node: MakeNode) -> None:
    node = make_node()
    assert node.client.get("/health").json()["nodeId"] == node.id
    facts = node.client.get("/datasets").json()[0]
    assert (facts["handle"], facts["format"], facts["exampleCount"]) == (HANDLE, "CSV", 120)
    assert facts["labelNames"] == sorted(TOPICS) and facts["fileSizeBytes"] == len(csv_file(120, 0))
    for path in ("/health", "/datasets"):
        assert node.client.get(path, headers={"X-Node-Key": "wrong"}).status_code == 403


@req("FR-088a", "NFR-SEC-004", "INV-02")
def test_datasets_are_stored_encrypted(make_node: MakeNode) -> None:
    node = make_node()
    for path in node.settings.dataset_dir.iterdir():
        assert "ሆስፒታል".encode() not in path.read_bytes()


@req("FR-087", "NFR-REL-002")
def test_every_failed_check_refuses_the_job(make_node: MakeNode, backend: Backend) -> None:
    node = make_node()
    good = backend.order(node.id)
    stranger = Backend(pem(Ed25519PrivateKey.generate()), backend.public_key_file)
    bad = {
        "forged signature": good | {"jobToken": stranger.token(good, node.id)},
        "expired": good | {"jobToken": backend.token(good, node.id, lifetime=-1)},
        "other node": good | {"jobToken": backend.token(good, str(uuid.uuid4()))},
        "other issuer": good | {"jobToken": backend.token(good, node.id, iss="someone")},
        "changed settings": good | {"hyperparameters": C2D | {"epochs": 9}},
        "changed dataset": good | {"datasetHandle": "other.csv"},
        "unknown dataset": backend.order(node.id, datasetHandle="other.csv"),
        "unknown template": backend.order(node.id, templateId="own-code"),
        "outside limits": backend.order(node.id, C2D | {"epochs": 99}),
        "no token": good | {"jobToken": ""},
    }
    for name, order in bad.items():
        response = node.client.post("/c2d/jobs", json=order)
        assert response.status_code == 403, name
        assert set(response.json()) == {"code", "message", "details"}
    node.approvals.approved = False
    response = node.client.post("/c2d/jobs", json=good)
    assert response.status_code == 403 and "blockchain" in response.json()["message"]
    entries = log_of(node)
    assert len(entries) == len(bad) + 1
    assert all(item["decision"] == "refused" and item["reason"] for item in entries)
    assert node.work_files() == []


def test_an_unreachable_chain_is_a_reason_to_try_again(
    make_node: MakeNode, backend: Backend
) -> None:
    node = make_node()
    node.approvals.error = ChainUnavailable("The blockchain did not answer")
    assert node.client.post("/c2d/jobs", json=backend.order(node.id)).status_code == 503


@req("FR-087", "FR-088a")
def test_a_changed_dataset_is_noticed(make_node: MakeNode, backend: Backend) -> None:
    node = make_node()
    facts = node.settings.dataset_dir / f"{HANDLE}.json"
    facts.write_text(facts.read_text().replace('"exampleCount": 120', '"exampleCount": 999'))
    response = node.client.post("/c2d/jobs", json=backend.order(node.id))
    assert response.status_code == 403 and "could not be opened" in response.json()["message"]
    assert node.work_files() == []


@req("FR-088a", "FR-089", "FR-090", "FR-091", "FR-093", "NFR-SEC-008")
@pytest.mark.training
def test_a_job_trains_on_the_node_and_returns_only_results(
    make_node: MakeNode, backend: Backend
) -> None:
    node = make_node()
    order = backend.order(node.id)
    for _ in range(2):  # A repeated order starts nothing new.
        assert node.client.post("/c2d/jobs", json=order).status_code == 202
    assert len(node.work_files()) == 1
    other = node.client.post("/c2d/jobs", json=backend.order(node.id))
    assert other.status_code == 503 and other.json()["code"] == "busy"

    status = node.finished(order["jobId"])
    assert status["state"] == "Completed" and status["currentEpoch"] == 3
    assert [item["epoch"] for item in status["metrics"]] == [1, 2, 3]
    assert set(status["metrics"][0]) == {
        "epoch", "exampleCount", "durationSeconds", "accuracy", "macroF1", "loss",
    }  # fmt: skip
    result = status["result"]
    assert (result["trainingExamples"], result["validationExamples"]) == (96, 24)
    assert result["splitSeed"] == 42 and result["accuracy"] > 0.5
    model = node.client.get(f"/c2d/jobs/{order['jobId']}/model").content
    assert read_model(model)[0]["labelNames"] == sorted(TOPICS)

    assert node.work_files() == []
    folder = node.settings.result_dir / order["jobId"]
    assert not (folder / "order.json").exists()
    kept = b"".join(path.read_bytes() for path in folder.iterdir())
    kept += json.dumps(status).encode() + node.settings.job_log_file.read_bytes()
    for word in " ".join(TOPICS.values()).split():
        assert word.encode() not in kept
    assert [e["decision"] for e in log_of(node)] == ["accepted", "refused", "ended"]


@req("FR-092", "FR-083b", "NFR-PERF-003", "NFR-REL-005", "FR-088a")
@pytest.mark.training
def test_a_cancelled_job_stops_at_once_and_leaves_nothing(
    make_node: MakeNode, backend: Backend
) -> None:
    node = make_node(csv_file(4000))
    order = backend.order(node.id, LONG, templateId="text-cnn")
    node.client.post("/c2d/jobs", json=order)
    wait_until(lambda: node.status(order["jobId"]), lambda s: s["metrics"])
    started = time.monotonic()
    assert node.client.post(f"/jobs/{order['jobId']}/cancel").status_code == 200
    status = node.finished(order["jobId"])
    assert time.monotonic() - started < 10
    assert status["state"] == "Cancelled" and status["result"] is None
    assert node.client.get(f"/c2d/jobs/{order['jobId']}/model").status_code == 409
    assert node.work_files() == [] and not _processes_with(order["jobId"])


@req("FR-088a", "NFR-REL-005")
@pytest.mark.training
def test_a_crashed_job_is_failed_and_cleaned(make_node: MakeNode, backend: Backend) -> None:
    node = make_node(csv_file(4000))
    order = backend.order(node.id, LONG, templateId="text-cnn")
    node.client.post("/c2d/jobs", json=order)
    for process in wait_until(lambda: _processes_with(order["jobId"]), bool):
        os.kill(process, signal.SIGKILL)
    status = node.finished(order["jobId"])
    assert status["state"] == "Failed" and status["failureReason"]
    assert node.work_files() == []


@req("FR-086", "FR-092")
@pytest.mark.training
def test_the_node_has_a_time_limit_of_its_own(
    make_node: MakeNode, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = make_node(csv_file(4000))
    monkeypatch.setattr(node.settings, "max_job_minutes", 0.05)  # three seconds
    order = backend.order(node.id, LONG, templateId="text-cnn")
    node.client.post("/c2d/jobs", json=order)
    status = node.finished(order["jobId"], 20)
    assert (status["state"], status["failureReason"]) == ("Failed", "time limit reached")
    assert node.work_files() == []


@req("FR-088b")
def test_a_restarted_node_first_deletes_old_copies(make_node: MakeNode) -> None:
    node = make_node()
    left = node.settings.work_dir / str(uuid.uuid4())
    left.mkdir()
    (left / "dataset").write_text("left over")
    with TestClient(create_app(node.settings, node.approvals)):
        assert node.work_files() == []


def test_a_model_cannot_carry_code(tmp_path: Path) -> None:
    import numpy as np

    buffer = io.BytesIO()
    np.savez(buffer, evil=np.array([object()], dtype=object))
    with pytest.raises((ValueError, KeyError)):
        read_model(buffer.getvalue())


def _processes_with(text: str) -> list[int]:
    found = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if text.encode() in path.read_bytes():
                found.append(int(path.parent.name))
        except OSError:
            continue
    return found
