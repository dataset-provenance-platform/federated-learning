"""A researcher's own model on its way through the services."""

import json
import uuid
from base64 import b64encode
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from common.sealing import CannotOpen, ServiceKey, seal
from evaluator.app import create_app as create_evaluator
from evaluator.config import EvaluatorSettings
from node_agent.chain import ChainUnavailable
from tests import samples
from tests.conftest import C2D, Backend, Node, pem, wait_until
from tests.samples import DESIGNS, csv_file, design
from tests.test_federated import KEY, LABELS, SETTINGS, Federation, federation
from tests.test_node_agent import log_of
from training.catalog import OWN_DESIGN
from training.engine import Trainer
from training.package import Package, fingerprint, read_result, write

__all__ = ["federation"]

req = pytest.mark.req
MakeNode = Callable[..., Node]
# Something that is easy to find in a file, if a design ever reached one
SECRET = "salt-that-must-stay-secret"


class Platform:
    """The backend's part: one approved model, encrypted for whoever asks."""

    def __init__(self, name: str = "convolution", **changes: Any) -> None:
        self.design = DESIGNS[name]
        self.package = write(Package(self.design, SECRET, **changes))
        self.reference = fingerprint(self.package)
        self.key = ServiceKey()

    def model(self, public_key: str, purpose: str, **changes: Any) -> dict[str, str]:
        sealed = seal(public_key, self.package, purpose)
        return {
            "reference": self.reference,
            "package": b64encode(sealed).decode(),
            "resultKey": self.key.public,
        } | changes

    def order(self, backend: Backend, node: Node, **changes: Any) -> dict[str, Any]:
        job_id = changes.setdefault("jobId", str(uuid.uuid4()))
        public_key = node.client.get("/health").json()["modelKey"]
        values = {"templateId": OWN_DESIGN, "model": self.model(public_key, job_id)} | changes
        return backend.order(node.id, values.pop("parameters", None), **values)


def files_below(folder: Path) -> bytes:
    return b"\n".join(path.read_bytes() for path in folder.rglob("*") if path.is_file())


# Encryption


@req("OM-14")
def test_only_the_named_service_opens_a_message_for_the_named_purpose() -> None:
    key, other = ServiceKey(), ServiceKey()
    sealed = seal(key.public, b"a design", "job 1")
    assert key.open(sealed, "job 1") == b"a design"
    assert b"design" not in sealed and seal(key.public, b"a design", "job 1") != sealed
    changed = sealed[:-1] + bytes([sealed[-1] ^ 1])
    for opener, content, purpose in (
        (other, sealed, "job 1"),
        (key, sealed, "job 2"),
        (key, changed, "job 1"),
        (key, sealed[:20], "job 1"),
        (key, b"", "job 1"),
        (key, bytes(80), "job 1"),
    ):
        with pytest.raises(CannotOpen):
            opener.open(content, purpose)


# The node's own checks


@req("OM-12", "OM-13", "FR-087")
def test_the_node_refuses_a_model_that_was_not_approved(
    make_node: MakeNode, backend: Backend
) -> None:
    node, platform = make_node(), Platform()
    node.approvals.approved_models.add(platform.reference)
    good = platform.order(backend, node)
    other = Platform("gru")
    stranger = Backend(pem(Ed25519PrivateKey.generate()), backend.public_key_file)
    key = node.client.get("/health").json()["modelKey"]

    swapped = platform.order(backend, node)
    swapped["model"]["package"] = other.model(key, swapped["jobId"])["package"]
    changed_reference = json.loads(json.dumps(good))
    changed_reference["model"]["reference"] = other.reference
    changed_key = json.loads(json.dumps(good))
    changed_key["model"]["resultKey"] = ServiceKey().public
    bad_design = Platform()
    bad_design.package = write(Package(design(samples.EMBEDDING, samples.DENSE), SECRET))
    bad_design.reference = fingerprint(bad_design.package)
    node.approvals.approved_models.add(bad_design.reference)
    bad = {
        "no model": backend.order(node.id, templateId=OWN_DESIGN),
        "installed template with a model": platform.order(backend, node, templateId="text-cnn"),
        "forged token": good | {"jobToken": stranger.token(good, node.id)},
        "token without the model": good | {"jobToken": backend.token(good | {"model": 0}, node.id)},
        "other fingerprint": changed_reference,
        "other key for the result": changed_key,
        "other package": swapped,
        "impossible design": bad_design.order(backend, node),
        "not approved on the blockchain": other.order(backend, node),
    }
    for name, order in bad.items():
        response = node.client.post("/c2d/jobs", json=order)
        assert response.status_code == 403, name
    assert "approval of this model" in response.json()["message"]
    node.approvals.approved = False
    response = node.client.post("/c2d/jobs", json=good)
    assert response.status_code == 403 and "this request" in response.json()["message"]
    assert [item["decision"] for item in log_of(node)] == ["refused"] * (len(bad) + 1)
    assert node.work_files() == [] and SECRET.encode() not in files_below(node.settings.result_dir)


@req("OM-13", "OM-14")
def test_the_backend_may_try_again_after_a_restart_or_an_outage(
    make_node: MakeNode, backend: Backend
) -> None:
    node, platform = make_node(), Platform()
    node.approvals.approved_models.add(platform.reference)
    job_id = str(uuid.uuid4())
    # The node had this key before it restarted.
    old = platform.model(ServiceKey().public, job_id)
    response = node.client.post(
        "/c2d/jobs", json=platform.order(backend, node, jobId=job_id, model=old)
    )
    assert (response.status_code, response.json()["code"]) == (503, "key_changed")
    node.approvals.error = ChainUnavailable("The blockchain did not answer")
    response = node.client.post("/c2d/jobs", json=platform.order(backend, node))
    assert (response.status_code, response.json()["code"]) == (503, "chain_unavailable")


# Training


@req("OM-13", "OM-14", "OM-15", "OM-16", "OM-18")
@pytest.mark.training
def test_a_node_trains_a_design_without_keeping_it(make_node: MakeNode, backend: Backend) -> None:
    node, platform = make_node(), Platform()
    node.approvals.approved_models.add(platform.reference)
    order = platform.order(backend, node)
    assert node.client.post("/c2d/jobs", json=order).status_code == 202
    status = node.finished(order["jobId"])
    assert status["state"] == "Completed" and status["currentEpoch"] == 3, status

    # The file on the owner's computer is unreadable there. The backend opens it.
    sealed = node.client.get(f"/c2d/jobs/{order['jobId']}/model").content
    content = platform.key.open(sealed, order["jobId"])
    found, weights, labels = read_result(content)
    assert (found, labels) == (platform.design, LABELS)
    kept = files_below(node.settings.result_dir) + files_below(node.settings.work_dir)
    kept += node.settings.job_log_file.read_bytes()
    for trace in (SECRET.encode(), b"convolution", b"embedding_1", b'"layers"'):
        assert trace not in kept
    assert platform.reference in log_of(node)[0]["reason"]

    # A result can start the next training, which goes on where the first one ended.
    again = Platform(weights=weights, label_names=labels)
    node.approvals.approved_models.add(again.reference)
    order = again.order(backend, node, parameters=C2D | {"epochs": 1})
    assert node.client.post("/c2d/jobs", json=order).status_code == 202
    better = node.finished(order["jobId"])
    assert better["metrics"][0]["loss"] < status["metrics"][-1]["loss"]


@req("OM-03", "OM-13")
@pytest.mark.training
def test_an_unstable_model_ends_with_advice(make_node: MakeNode, backend: Backend) -> None:
    import numpy as np

    start = Trainer(OWN_DESIGN, LABELS, C2D, Package(DESIGNS["average"], ""))
    huge = {"embedding_1.weight": np.full_like(start.parameters()[0], 3e38)}
    node, platform = make_node(), Platform("average", weights=huge)
    node.approvals.approved_models.add(platform.reference)
    order = platform.order(backend, node)
    assert node.client.post("/c2d/jobs", json=order).status_code == 202
    status = node.finished(order["jobId"])
    assert status["state"] == "Failed" and "smaller learning rate" in status["failureReason"]


@req("OM-12", "OM-14", "OM-15", "OM-16", "FR-094", "FR-105")
@pytest.mark.training
def test_three_nodes_train_a_design_and_it_is_compared(
    federation: Federation, backend: Backend, tmp_path: Path
) -> None:
    platform, server = Platform(), federation.server
    server_key = server.get("/health").json()["modelKey"]
    body = {
        "jobId": federation.job_id,
        "rounds": SETTINGS["rounds"],
        "clients": 3,
        "roundTimeoutSeconds": 60,
        "templateId": OWN_DESIGN,
        "hyperparameters": SETTINGS,
        "labelNames": LABELS,
    }
    assert server.post("/jobs", json=body).status_code == 403
    old = body | {"model": platform.model(ServiceKey().public, federation.job_id)}
    assert server.post("/jobs", json=old).status_code == 503
    body["model"] = platform.model(server_key, federation.job_id)
    assert server.post("/jobs", json=body).status_code == 202
    for node in federation.nodes:
        node.approvals.approved_models.add(platform.reference)
        order = platform.order(backend, node, parameters=SETTINGS, jobId=federation.job_id)
        order["aggregationServer"] = federation.address
        assert node.client.post("/fl/clients", json=order).status_code == 202
        federation.requests.append(order["requestId"])
    begin = {"requestIds": federation.requests}
    assert server.post(f"/jobs/{federation.job_id}/begin", json=begin).status_code == 200
    status = federation.finished()
    assert status["state"] == "Completed", status
    assert status["result"]["accuracy"] > 0.8
    model = platform.key.open(
        server.get(f"/jobs/{federation.job_id}/model").content, federation.job_id
    )
    assert read_result(model)[0] == platform.design
    kept = files_below(federation.folder)
    kept += b"".join(files_below(node.settings.result_dir) for node in federation.nodes)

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
    run_id = str(uuid.uuid4())
    path = f"/evaluations/{run_id}"
    with TestClient(create_evaluator(settings), headers={"X-Service-Key": KEY}) as evaluator:
        key = evaluator.get("/health").json()["modelKey"]
        order = {
            "evaluationId": run_id,
            "templateId": OWN_DESIGN,
            "hyperparameters": SETTINGS,
            "labelNames": LABELS,
            "trainingExamples": status["result"]["trainingExamples"],
            "model": platform.model(key, run_id),
        }
        evaluator.put(f"{path}/model", content=seal(ServiceKey().public, model, run_id))
        assert evaluator.post("/evaluations", json=order).status_code == 503
        evaluator.put(f"{path}/model", content=seal(key, model, run_id))
        assert evaluator.post("/evaluations", json=order).status_code == 202
        compared = wait_until(lambda: evaluator.get(path).json(), lambda s: s["state"] != "Running")
    assert compared["state"] == "Completed", compared
    assert compared["result"]["federated"]["accuracy"] > 0.8
    assert compared["result"]["baseline"]["accuracy"] > 0.8
    kept += files_below(tmp_path / "runs")
    for trace in (SECRET.encode(), b"convolution", b"embedding_1"):
        assert trace not in kept
