"""The child side of a job: reads its order and reports events to the parent service."""

import json
import logging
import math
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from common.sealing import seal

ORDER_FILE, EVENTS_FILE, MODEL_FILE = "order.json", "events.jsonl", "model.npz"


class JobFailed(Exception):
    """Ends the job with a reason that is safe to show to people."""

    def __init__(self, reason: str, *, dataset_unavailable: bool = False) -> None:
        super().__init__(reason)
        self.reason, self.dataset_unavailable = reason, dataset_unavailable


def check_stable(loss: float) -> None:
    """Stop a training that has no usable result, with advice instead of a list of "NaN"."""
    if not math.isfinite(loss):
        raise JobFailed(
            "the training became unstable: the error grew without end. "
            "A smaller learning rate or a normalization layer usually helps"
        )


def describe_private(private: dict[str, bytes]) -> bytes:
    """The first line of the private channel: the name and size of each part."""
    return json.dumps({name: len(content) for name, content in private.items()}).encode() + b"\n"


def _read_private(channel: IO[bytes]) -> dict[str, bytes]:
    sizes = json.loads(channel.readline() or b"{}")
    return {name: channel.read(size) for name, size in sizes.items()}


class Worker:
    """One job in a process of its own, so that stopping it really stops all its work."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        # A researcher's model, for example. It exists only in the memory of this process.
        self.private = _read_private(sys.stdin.buffer)
        self.order: dict[str, Any] = json.loads((folder / ORDER_FILE).read_text())
        self._events = (folder / EVENTS_FILE).open("a", encoding="utf-8")

    def report(self, kind: str, **values: Any) -> None:
        self._events.write(json.dumps({"type": kind} | values) + "\n")
        self._events.flush()

    def complete(self, model: bytes, result: dict[str, Any]) -> None:
        """Keep the model until the backend fetches it. An own model is encrypted first."""
        own = self.order.get("model")
        if own:
            model = seal(own["resultKey"], model, self.order["jobId"])
        partial = self.folder / f"{MODEL_FILE}.partial"
        partial.write_bytes(model)
        partial.replace(self.folder / MODEL_FILE)
        self.report("completed", result=result)


def run(work: Callable[[Worker], None]) -> None:
    """Entry point of every job process: `python -m <module> <job folder>`."""
    logging.basicConfig(level=logging.INFO)
    worker = Worker(Path(sys.argv[1]))
    _stop_with_parent()
    code = _run(work, worker)
    # Flower leaves threads behind when a job fails. They must not keep the process alive.
    logging.shutdown()
    os._exit(code)


def _run(work: Callable[[Worker], None], worker: Worker) -> int:
    try:
        work(worker)
    except JobFailed as failure:
        worker.report(
            "failed", reason=failure.reason, datasetUnavailable=failure.dataset_unavailable
        )
        return 1
    except Exception as error:
        # Only the type and the place: a message could quote a training example.
        place = traceback.extract_tb(error.__traceback__)[-1]
        logging.error("%s at %s:%s", type(error).__name__, place.filename, place.lineno)
        worker.report("failed", reason="the training process stopped because of an error")
        return 1
    return 0


def _stop_with_parent() -> None:
    """End this process when the service that started it is gone."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
