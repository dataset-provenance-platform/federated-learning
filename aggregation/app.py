"""The aggregation server's HTTP interface for the backend (CI-5)."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Response
from pydantic import Field

from aggregation.config import BEGIN_FILE, AggregationSettings
from common.http import UUID_PATTERN, VERSION, Message, ServiceError, key_check, use_error_format
from common.jobs import Job, JobStore
from common.own_model import OwnModel, open_package
from common.sealing import ServiceKey
from training.catalog import FL_PARAMETERS, problem_with


class FlOrder(Message):
    job_id: str = Field(pattern=UUID_PATTERN)
    rounds: int = Field(ge=1, le=10)
    clients: int = Field(ge=3, le=5)
    round_timeout_seconds: int = Field(default=300, ge=1, le=3600)
    template_id: str
    hyperparameters: dict[str, float]
    label_names: list[str] = Field(min_length=2, max_length=100)
    # Only for a researcher's own model
    model: OwnModel | None = None


class Participants(Message):
    request_ids: list[str] = Field(min_length=3, max_length=5)


def create_app(settings: AggregationSettings | None = None) -> FastAPI:
    settings = settings or AggregationSettings()  # type: ignore[call-arg]
    jobs = JobStore(settings.result_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.stop_all()

    app = FastAPI(title="Aggregation server", version=VERSION, lifespan=lifespan)
    use_error_format(app)
    check = key_check("X-Service-Key", settings.aggregation_key.get_secret_value())
    app.include_router(_routes(jobs, settings), dependencies=[Depends(check)])
    return app


def _routes(jobs: JobStore, settings: AggregationSettings) -> APIRouter:
    router = APIRouter()
    key = ServiceKey()

    def known(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise ServiceError(404, "unknown_job", "This server does not know the job")
        return job

    @router.get("/health", summary="Version of the server")
    def health() -> dict[str, str]:
        state = "training" if jobs.active() else "idle"
        return {"version": VERSION, "state": state, "modelKey": key.public}

    @router.post("/jobs", status_code=202, summary="Start the Flower server for a job")
    def start(order: FlOrder) -> dict[str, str]:
        problem = problem_with(order.template_id, order.hyperparameters, FL_PARAMETERS)
        if problem:
            raise ServiceError(422, "invalid", problem)
        with jobs.lock:
            if jobs.get(order.job_id) is None:
                if jobs.active():
                    raise ServiceError(409, "busy", "Another job is being aggregated")
                package = open_package(order.template_id, order.model, key, order.job_id)
                details = order.model_dump(by_alias=True, exclude={"model"}) | {
                    "model": order.model.facts() if order.model else None,
                    "flowerAddress": settings.flower_address,
                    "certificateFiles": settings.certificate_files(),
                    "publicKeyFile": str(settings.backend_public_key_file.resolve()),
                    "joinTimeoutSeconds": settings.join_timeout_seconds,
                }
                job = Job(
                    order.job_id,
                    "aggregation.fl_server",
                    jobs.new_folder(order.job_id),
                    details,
                    threads=settings.training_threads,
                    time_limit_minutes=settings.max_job_minutes,
                    private={"package": package} if package else None,
                )
                jobs.add(job)
        return {"jobId": order.job_id}

    @router.post("/jobs/{job_id}/begin", summary="Name the nodes that accepted the job")
    def begin(job_id: str, participants: Participants) -> dict[str, str]:
        file = known(job_id).folder / BEGIN_FILE
        partial = file.with_suffix(".partial")
        partial.write_text(json.dumps(participants.request_ids))
        partial.replace(file)
        return {"jobId": job_id}

    @router.get("/jobs/{job_id}", summary="State and metrics of each round")
    def status(job_id: str) -> dict[str, Any]:
        found = known(job_id).status()
        # No secure aggregation or differential privacy is installed (FR-101).
        return found | {"currentRound": len(found["metrics"]), "safeguards": "None"}

    @router.get("/jobs/{job_id}/model", summary="The global model of a Completed job")
    def model(job_id: str) -> Response:
        content = known(job_id).model()
        if content is None:
            raise ServiceError(409, "not_completed", "The job is not completed")
        return Response(content, media_type="application/octet-stream")

    @router.post("/jobs/{job_id}/cancel", summary="Stop a job")
    def cancel(job_id: str) -> dict[str, str]:
        known(job_id).stop()
        return {"jobId": job_id}

    return router
