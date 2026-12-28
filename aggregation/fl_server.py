"""The Flower server of one job, in a process of its own (FR-094)."""

import json
import time
from pathlib import Path

from flwr.common import parameters_to_ndarrays
from flwr.server import ServerConfig, start_server
from flwr.server.client_manager import ClientManager

from aggregation.config import BEGIN_FILE
from aggregation.strategy import ProvenanceFedAvg
from common.own_model import package_of
from common.tokens import InvalidToken, read_token
from common.worker import JobFailed, Worker, run
from training.engine import Trainer
from training.model_file import write_model


def work(worker: Worker) -> None:
    order = worker.order
    own = package_of(worker.private)
    trainer = Trainer(order["templateId"], order["labelNames"], order["hyperparameters"], own)
    public_key = Path(order["publicKeyFile"]).read_text()

    def wait_for_clients(manager: ClientManager) -> list[str]:
        """Wait for the backend's list of accepted nodes, then for those nodes."""
        deadline = time.monotonic() + order["joinTimeoutSeconds"]
        begin = worker.folder / BEGIN_FILE
        while not begin.exists():
            if time.monotonic() > deadline:
                raise JobFailed("the backend did not confirm the participating nodes")
            time.sleep(0.2)
        expected: list[str] = json.loads(begin.read_text())
        # Missing nodes are handled by the rounds, which name them.
        manager.wait_for(len(expected), max(1, int(deadline - time.monotonic())))
        return expected

    def identify(job_token: str) -> str | None:
        try:
            token = read_token(job_token, public_key)
        except InvalidToken:
            return None
        return token.request_id if token.job_id == order["jobId"] else None

    strategy = ProvenanceFedAvg(trainer.parameters(), wait_for_clients, identify, worker.report)
    files = [Path(name).read_bytes() for name in order["certificateFiles"]]
    start_server(
        server_address=order["flowerAddress"],
        config=ServerConfig(order["rounds"], order["roundTimeoutSeconds"]),
        strategy=strategy,
        certificates=(files[0], files[1], files[2]) if files else None,
    )
    if strategy.model is None:
        raise JobFailed("no model was trained")
    trainer.load(parameters_to_ndarrays(strategy.model))
    worker.complete(write_model(trainer, order["templateId"]), strategy.result)


if __name__ == "__main__":
    run(work)
