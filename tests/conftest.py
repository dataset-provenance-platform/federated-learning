import secrets
import socket
import time
import uuid
from base64 import b64encode
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from common.tokens import ISSUER
from node_agent.app import create_app
from node_agent.config import NodeSettings
from node_agent.vault import Vault
from tests.samples import csv_file

NODE_KEY = "node-key-for-tests-only"
HANDLE = "news.csv"
C2D = {"epochs": 3, "learningRate": 0.01, "batchSize": 32}


class FakeApprovals:
    """Answers like the two contracts."""

    def __init__(self) -> None:
        self.approved = True
        self.approved_models: set[str] = set()
        self.error: Exception | None = None

    def is_approved(self, request_id: str) -> bool:
        if self.error:
            raise self.error
        return self.approved

    def is_model_approved(self, request_id: str, reference: str) -> bool:
        return self.is_approved(request_id) and reference in self.approved_models


def pem(key: Ed25519PrivateKey) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


@dataclass
class Backend:
    """Signs orders as the backend does."""

    private_key: str
    public_key_file: Path

    def order(
        self, node_id: str, parameters: dict[str, float] | None = None, **changes: Any
    ) -> dict[str, Any]:
        body = {
            "jobId": str(uuid.uuid4()),
            "requestId": str(uuid.uuid4()),
            "datasetHandle": HANDLE,
            "templateId": "text-embedding-bag",
            "hyperparameters": parameters or C2D,
        } | changes
        return body | {"jobToken": self.token(body, node_id)}

    def token(self, body: dict[str, Any], node_id: str, lifetime: int = 300, **claims: Any) -> str:
        now = int(time.time())
        names = ("jobId", "requestId", "datasetHandle", "templateId", "hyperparameters")
        values = {name: body[name] for name in names}
        if body.get("model"):
            values["modelRef"] = body["model"]["reference"]
            values["resultKey"] = body["model"]["resultKey"]
        values |= {"iss": ISSUER, "aud": node_id, "iat": now, "exp": now + lifetime} | claims
        return jwt.encode(values, self.private_key, algorithm="EdDSA")


@pytest.fixture(scope="session")
def backend(tmp_path_factory: pytest.TempPathFactory) -> Backend:
    key = Ed25519PrivateKey.generate()
    file = tmp_path_factory.mktemp("keys") / "backend.pub"
    file.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    return Backend(pem(key), file)


@dataclass
class Node:
    settings: NodeSettings
    client: TestClient
    vault: Vault
    approvals: FakeApprovals = field(default_factory=FakeApprovals)

    @property
    def id(self) -> str:
        return self.settings.node_id

    def status(self, job_id: str) -> dict[str, Any]:
        return self.client.get(f"/c2d/jobs/{job_id}").json()

    def finished(self, job_id: str, seconds: float = 60) -> dict[str, Any]:
        return wait_until(lambda: self.status(job_id), lambda s: s["state"] != "Running", seconds)

    def work_files(self) -> list[Path]:
        return list(self.settings.work_dir.iterdir())


def wait_until(read: Callable[[], Any], done: Callable[[Any], bool], seconds: float = 60) -> Any:
    deadline = time.monotonic() + seconds
    while not done(value := read()):
        assert time.monotonic() < deadline, f"Still waiting: {value}"
        time.sleep(0.1)
    return value


@pytest.fixture
def make_node(tmp_path: Path, backend: Backend) -> Iterator[Callable[..., Node]]:
    opened: list[TestClient] = []

    def make(content: bytes | None = None, **changes: Any) -> Node:
        folder = tmp_path / f"node-{len(opened) + 1}"
        key = secrets.token_bytes(32)
        settings = NodeSettings(
            _env_file=None,
            **{
                "node_id": str(uuid.uuid4()),
                "node_api_key": NODE_KEY,
                "backend_public_key_file": backend.public_key_file,
                "dataset_dir": folder / "datasets",
                "dataset_key": b64encode(key).decode(),
                "work_dir": folder / "work",
                "result_dir": folder / "results",
                "job_log_file": folder / "jobs.log",
                "training_threads": 2,
            }
            | changes,
        )
        vault = Vault(settings.dataset_dir, key)
        vault.add(HANDLE, content or csv_file(120, seed=len(opened)))
        approvals = FakeApprovals()
        client = TestClient(create_app(settings, approvals), headers={"X-Node-Key": NODE_KEY})
        client.__enter__()
        opened.append(client)
        return Node(settings, client, vault, approvals)

    yield make
    for client in opened:
        client.__exit__(None, None, None)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
