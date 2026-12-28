"""The parent side of a job: starts a process, reads its events and stops it."""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common.worker import EVENTS_FILE, MODEL_FILE, ORDER_FILE, describe_private

ROOT = Path(__file__).parents[1]
STOP_SECONDS = 5
KEEP_ENDED_JOBS = 20


class Job:
    """A child process in a session of its own, with its state and progress."""

    def __init__(
        self,
        job_id: str,
        module: str,
        folder: Path,
        order: dict[str, Any],
        *,
        threads: int,
        time_limit_minutes: int,
        on_end: Callable[[], None] = lambda: None,
        private: dict[str, bytes] | None = None,
    ) -> None:
        """Private content goes from memory to memory. It is never written to the job folder."""
        self.id, self.folder = job_id, folder
        self._on_end = on_end
        self._started = time.monotonic()
        self._ended: float | None = None
        self._stop_reason: str | None = None
        self._lock = threading.Lock()
        self._finished = threading.Event()
        (folder / ORDER_FILE).write_text(json.dumps(order), encoding="utf-8")
        with (folder / "process.log").open("wb") as log:
            self._process = subprocess.Popen(
                [sys.executable, "-m", module, str(folder)],
                stdin=subprocess.PIPE if private else subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=_child_environment(threads),
                cwd=ROOT,
            )
        if private:
            threading.Thread(target=self._hand_over, args=(private,), daemon=True).start()
        threading.Thread(
            target=self._supervise, args=(time_limit_minutes * 60,), daemon=True
        ).start()

    def _hand_over(self, private: dict[str, bytes]) -> None:
        # The process may end before it has read everything, for example when it is cancelled.
        with contextlib.suppress(OSError), self._process.stdin as channel:
            channel.write(describe_private(private))
            for content in private.values():
                channel.write(content)

    def _supervise(self, limit_seconds: float) -> None:
        try:
            self._process.wait(limit_seconds)
        except subprocess.TimeoutExpired:
            self._terminate("time limit reached")
        # Children of the process may still run, for example a Flower client.
        self._signal(signal.SIGKILL)
        self._on_end()
        self._ended = time.monotonic()
        self._finished.set()

    @property
    def is_active(self) -> bool:
        return self._ended is None

    def stop(self) -> None:
        """Cancel the job. Returns when its processes are gone and its data is deleted."""
        self._terminate("cancelled")
        self._finished.wait(2 * STOP_SECONDS)

    def _terminate(self, reason: str) -> None:
        with self._lock:
            if self._process.poll() is not None:
                return
            self._stop_reason = reason
            self._signal(signal.SIGTERM)
            try:
                self._process.wait(STOP_SECONDS)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                self._process.wait()

    def _signal(self, number: signal.Signals) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, number)

    def events(self) -> list[dict[str, Any]]:
        path = self.folder / EVENTS_FILE
        if not path.exists():
            return []
        # The last line may still be being written.
        lines = path.read_text(encoding="utf-8").split("\n")[:-1]
        return [json.loads(line) for line in lines]

    def model(self) -> bytes | None:
        """The trained model, only when the job completed (NFR-REL-005)."""
        path = self.folder / MODEL_FILE
        return path.read_bytes() if self.status()["state"] == "Completed" else None

    def status(self) -> dict[str, Any]:
        active, events = self.is_active, self.events()
        by_type = {event["type"]: event for event in events}
        completed, failed = by_type.get("completed"), by_type.get("failed", {})
        state, reason = "Running", None
        if not active:
            if completed:
                state = "Completed"
            elif self._stop_reason == "cancelled":
                state = "Cancelled"
            else:
                state = "Failed"
                reason = self._stop_reason or failed.get("reason") or "the training process stopped"
        end = self._ended if self._ended is not None else time.monotonic()
        return {
            "state": state,
            "elapsedSeconds": round(end - self._started, 1),
            "metrics": [
                {key: value for key, value in event.items() if key != "type"}
                for event in events
                if event["type"] == "metrics"
            ],
            "failureReason": reason,
            "datasetUnavailable": failed.get("datasetUnavailable", False),
            "result": completed["result"] if completed and state == "Completed" else None,
        }


class JobStore:
    """The jobs of a service. They are forgotten when the service restarts."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        empty(folder)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def active(self) -> Job | None:
        return next((job for job in self._jobs.values() if job.is_active), None)

    def new_folder(self, job_id: str) -> Path:
        self._forget_old()
        folder = self._folder / job_id
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        return folder

    def add(self, job: Job) -> None:
        self._jobs[job.id] = job

    def stop_all(self) -> None:
        for job in list(self._jobs.values()):
            job.stop()

    def _forget_old(self) -> None:
        ended = [job for job in self._jobs.values() if not job.is_active]
        for job in ended[: max(0, len(ended) - KEEP_ENDED_JOBS)]:
            del self._jobs[job.id]
            shutil.rmtree(job.folder, ignore_errors=True)


def empty(folder: Path) -> None:
    """Delete everything inside a folder, but keep the folder, which may be a mount."""
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()


def _child_environment(threads: int) -> dict[str, str]:
    """Only what training needs. The keys of the service stay in the service."""
    kept = ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "CLOCK_OFFSET_SECONDS")
    return {name: os.environ[name] for name in kept if name in os.environ} | {
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": str(threads),
        "FLWR_TELEMETRY_ENABLED": "0",
    }
