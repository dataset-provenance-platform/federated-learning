"""Decides about jobs and runs the accepted ones (3.2.11)."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from common import clock
from common.http import UUID_PATTERN, Message, ServiceError
from common.jobs import Job, JobStore, empty
from common.own_model import OwnModel, open_package
from common.sealing import ServiceKey
from common.tokens import InvalidToken, JobToken, read_token
from node_agent.chain import Approvals, ChainUnavailable
from node_agent.config import NodeSettings
from node_agent.vault import DatasetUnavailable, Vault
from training.catalog import C2D_PARAMETERS, FL_PARAMETERS, problem_with


class JobOrder(Message):
    """The body of Table 3.5. It must say the same as the signed token."""

    job_id: str = Field(pattern=UUID_PATTERN)
    request_id: str = Field(pattern=UUID_PATTERN)
    dataset_handle: str = Field(max_length=100)
    template_id: str = Field(max_length=60)
    hyperparameters: dict[str, float]
    job_token: str = Field(max_length=4_000)
    aggregation_server: str | None = Field(default=None, max_length=200)
    # Only for a researcher's own model
    model: OwnModel | None = None


class Refused(ServiceError):
    def __init__(self, reason: str) -> None:
        super().__init__(403, "job_refused", reason)


class NodeAgent:
    def __init__(self, settings: NodeSettings, approvals: Approvals) -> None:
        self._settings = settings
        self._approvals = approvals
        self._public_key = settings.backend_public_key_file.read_text()
        self.vault = Vault(settings.dataset_dir, settings.dataset_key_bytes())
        # Remove what an unexpected stop left behind, before any job is accepted (FR-088b).
        empty(settings.work_dir)
        self.jobs = JobStore(settings.result_dir)
        self._key = ServiceKey()

    def health(self) -> dict[str, Any]:
        disk = shutil.disk_usage(self._settings.result_dir)
        return {
            "nodeId": self._settings.node_id,
            "freeDiskBytes": disk.free,
            "modelKey": self._key.public,
        }

    def start_c2d(self, order: JobOrder) -> None:
        self._start(order, "node_agent.c2d_worker", C2D_PARAMETERS)

    def start_fl_client(self, order: JobOrder) -> None:
        if not order.aggregation_server:
            raise ServiceError(422, "invalid", "The aggregation server address is missing")
        self._start(order, "node_agent.fl_worker", FL_PARAMETERS)

    def stop(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            raise ServiceError(404, "unknown_job", "This node does not know the job")
        if job.is_active:
            job.stop()
            self._log(job_id, None, "stopped", "Instruction from the backend")

    def _start(self, order: JobOrder, module: str, parameters: tuple[str, ...]) -> None:
        with self.jobs.lock:
            if self.jobs.get(order.job_id):
                return  # The backend repeats an order when it missed the answer.
            try:
                package = self._authorize(order, parameters)
                if self.jobs.active():
                    raise ServiceError(503, "busy", "The node is running another job")
                self._run(order, module, package)
            except ServiceError as refusal:
                self._log(order.job_id, order.request_id, "refused", refusal.message)
                raise
            passed = "All checks passed"
            if order.model:
                passed += f", also for the researcher's model {order.model.reference}"
            self._log(order.job_id, order.request_id, "accepted", passed)

    def _authorize(self, order: JobOrder, parameters: tuple[str, ...]) -> bytes | None:
        """The checks of FR-087. The first one that fails refuses the job.

        Returns the decrypted package when the job trains a researcher's own model.
        """
        try:
            token = read_token(order.job_token, self._public_key)
        except InvalidToken as error:
            raise Refused(str(error)) from error
        expected = JobToken(
            node_id=self._settings.node_id,
            job_id=order.job_id,
            request_id=order.request_id,
            dataset_handle=order.dataset_handle,
            template_id=order.template_id,
            hyperparameters=order.hyperparameters,
            model_ref=order.model.reference if order.model else None,
            result_key=order.model.result_key if order.model else None,
        )
        if token != expected:
            raise Refused("The job token was not issued for this job on this node")
        if self.vault.facts(order.dataset_handle) is None:
            raise Refused("The dataset is not on this node")
        problem = problem_with(order.template_id, order.hyperparameters, parameters)
        if problem:
            raise Refused(problem)
        package = open_package(order.template_id, order.model, self._key, order.job_id)
        self._check_approvals(order)
        return package

    def _check_approvals(self, order: JobOrder) -> None:
        """Ask the blockchain itself. A mistake or a break-in at the backend is not enough."""
        request_id, model = order.request_id, order.model
        try:
            if not self._approvals.is_approved(request_id):
                raise Refused("The blockchain does not confirm the approval of this request")
            if model and not self._approvals.is_model_approved(request_id, model.reference):
                raise Refused("The blockchain does not confirm the approval of this model")
        except ChainUnavailable as error:
            raise ServiceError(503, "chain_unavailable", str(error)) from error

    def _run(self, order: JobOrder, module: str, package: bytes | None) -> None:
        """Decrypt into the work folder and start the job. The copy never outlives the job."""
        settings, work = self._settings, self._settings.work_dir / order.job_id
        facts = self.vault.facts(order.dataset_handle)
        assert facts is not None
        folder = self.jobs.new_folder(order.job_id)
        work.mkdir(mode=0o700)
        try:
            copy = work / "dataset"
            copy.touch(mode=0o600)
            copy.write_bytes(self.vault.open(order.dataset_handle))
            details = order.model_dump(by_alias=True, exclude={"model"}) | {
                "model": order.model.facts() if order.model else None,
                "workingCopy": str(copy.resolve()),
                "format": facts["format"],
                "caFile": str(settings.flower_ca_file.resolve()) if settings.flower_ca_file else "",
            }
            job = Job(
                order.job_id,
                module,
                folder,
                details,
                threads=settings.training_threads,
                time_limit_minutes=settings.max_job_minutes,
                on_end=lambda: self._clean(order.job_id, work),
                private={"package": package} if package else None,
            )
        except DatasetUnavailable as error:
            shutil.rmtree(work, ignore_errors=True)
            raise Refused(str(error)) from error
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        self.jobs.add(job)

    def _clean(self, job_id: str, work: Path) -> None:
        shutil.rmtree(work, ignore_errors=True)
        # The order held the job token, which nobody needs any more.
        (self._settings.result_dir / job_id / "order.json").unlink(missing_ok=True)
        self._log(job_id, None, "ended", "The decrypted copy was deleted")

    def _log(self, job_id: str, request_id: str | None, decision: str, reason: str) -> None:
        """The node's own record of every job (FR-093)."""
        entry = {
            "time": datetime.fromtimestamp(clock.now(), UTC).isoformat(timespec="seconds"),
            "jobId": job_id,
            "requestId": request_id,
            "decision": decision,
            "reason": reason,
        }
        path = self._settings.job_log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
