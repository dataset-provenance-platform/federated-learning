"""The node agent's HTTP interface (Table 3.5)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Response

from common.http import VERSION, ServiceError, key_check, use_error_format
from common.jobs import Job
from node_agent.agent import JobOrder, NodeAgent
from node_agent.chain import Approvals, ContractApprovals
from node_agent.config import NodeSettings


def create_app(settings: NodeSettings | None = None, approvals: Approvals | None = None) -> FastAPI:
    settings = settings or NodeSettings()  # type: ignore[call-arg]
    agent = NodeAgent(settings, approvals or ContractApprovals(settings))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        agent.jobs.stop_all()

    app = FastAPI(title="Data-owner node agent", version=VERSION, lifespan=lifespan)
    use_error_format(app)
    check = key_check("X-Node-Key", settings.node_api_key.get_secret_value())
    app.include_router(_routes(agent), dependencies=[Depends(check)])
    return app


def _routes(agent: NodeAgent) -> APIRouter:
    router = APIRouter()

    def known(job_id: str) -> Job:
        job = agent.jobs.get(job_id)
        if job is None:
            raise ServiceError(404, "unknown_job", "This node does not know the job")
        return job

    @router.get("/health", summary="Agent version, node ID and free disk space")
    def health() -> dict[str, Any]:
        return {"agentVersion": VERSION} | agent.health()

    @router.get("/datasets", summary="Facts about the datasets on this node")
    def datasets() -> list[dict[str, Any]]:
        return agent.vault.list()

    @router.post("/c2d/jobs", status_code=202, summary="Start a Compute-to-Data job")
    def start_c2d(order: JobOrder) -> dict[str, str]:
        agent.start_c2d(order)
        return {"jobId": order.job_id}

    @router.get("/c2d/jobs/{job_id}", summary="State and metrics of a job")
    def status(job_id: str) -> dict[str, Any]:
        found = known(job_id).status()
        return found | {"currentEpoch": len(found["metrics"])}

    @router.get("/c2d/jobs/{job_id}/model", summary="The model of a Completed job")
    def model(job_id: str) -> Response:
        content = known(job_id).model()
        if content is None:
            raise ServiceError(409, "not_completed", "The job is not completed")
        return Response(content, media_type="application/octet-stream")

    @router.post("/fl/clients", status_code=202, summary="Join a Federated Learning job")
    def start_fl_client(order: JobOrder) -> dict[str, str]:
        agent.start_fl_client(order)
        return {"jobId": order.job_id}

    @router.post("/jobs/{job_id}/cancel", summary="Stop a job of either kind")
    def cancel(job_id: str) -> dict[str, str]:
        agent.stop(job_id)
        return {"jobId": job_id}

    return router
