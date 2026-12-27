"""The evaluation environment's HTTP interface for the backend (FR-105, FR-106)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Body, Depends, FastAPI
from pydantic import Field

from common.http import UUID_PATTERN, VERSION, Message, ServiceError, key_check, use_error_format
from common.jobs import Job, JobStore
from evaluator.config import FL_MODEL_FILE, EvaluatorSettings
from training.catalog import FL_PARAMETERS, problem_with


class EvaluationOrder(Message):
    evaluation_id: str = Field(pattern=UUID_PATTERN)
    template_id: str
    hyperparameters: dict[str, float]
    label_names: list[str] = Field(min_length=2, max_length=100)
    # The baseline uses as many examples as the federated job, so that the comparison is fair.
    training_examples: int = Field(ge=1)


def create_app(settings: EvaluatorSettings | None = None) -> FastAPI:
    settings = settings or EvaluatorSettings()  # type: ignore[call-arg]
    jobs = JobStore(settings.evaluation_result_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.stop_all()

    app = FastAPI(title="Evaluation environment", version=VERSION, lifespan=lifespan)
    use_error_format(app)
    check = key_check("X-Service-Key", settings.evaluator_key.get_secret_value())
    app.include_router(_routes(jobs, settings), dependencies=[Depends(check)])
    return app


def _routes(jobs: JobStore, settings: EvaluatorSettings) -> APIRouter:
    router = APIRouter()
    uploaded: dict[str, bytes] = {}

    @router.get("/health", summary="Version of the service")
    def health() -> dict[str, str]:
        ready = (settings.evaluation_data_dir / "dataset.json").exists()
        return {"version": VERSION, "dataset": "ready" if ready else "missing"}

    @router.put("/evaluations/{evaluation_id}/model", summary="Send the federated model")
    def upload(
        evaluation_id: str, content: bytes = Body(media_type="application/octet-stream")
    ) -> dict[str, str]:
        uploaded[evaluation_id] = content
        return {"evaluationId": evaluation_id}

    @router.post("/evaluations", status_code=202, summary="Train the baseline and compare")
    def start(order: EvaluationOrder) -> dict[str, str]:
        problem = problem_with(order.template_id, order.hyperparameters, FL_PARAMETERS)
        if problem:
            raise ServiceError(422, "invalid", problem)
        with jobs.lock:
            if jobs.get(order.evaluation_id) is None:
                if jobs.active():
                    raise ServiceError(503, "busy", "Another baseline is being trained")
                model = uploaded.pop(order.evaluation_id, None)
                if model is None:
                    raise ServiceError(409, "model_missing", "Send the federated model first")
                folder = jobs.new_folder(order.evaluation_id)
                (folder / FL_MODEL_FILE).write_bytes(model)
                jobs.add(
                    Job(
                        order.evaluation_id,
                        "evaluator.baseline_worker",
                        folder,
                        order.model_dump(by_alias=True)
                        | {"dataDir": str(settings.evaluation_data_dir.resolve())},
                        threads=settings.training_threads,
                        time_limit_minutes=settings.max_job_minutes,
                    )
                )
        return {"evaluationId": order.evaluation_id}

    @router.get("/evaluations/{evaluation_id}", summary="State and scores")
    def status(evaluation_id: str) -> dict[str, Any]:
        job = jobs.get(evaluation_id)
        if job is None:
            raise ServiceError(404, "unknown_evaluation", "This service does not know the run")
        return job.status()

    return router
