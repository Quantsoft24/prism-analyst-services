"""PRISM Studio — minimal REST surface (R1).

Exposes the component catalog, graph validation, an inline (no-persist) run for quick
iteration, and workflow save/list/run-by-id (persisted, firm-scoped). This is the
seam the R2 canvas and R3 AI composer will build on.

R1 uses the stub component registry (`default_registry()`); R6 swaps in the real
component set. Endpoints are internal-facing until the customer-facing gate opens.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.auth import get_current_firm_id
from src.core.database import get_session
from src.studio.ai.architect import ComposeResult, compose as ai_compose
from src.studio.engine.graph import WorkflowGraph
from src.studio.engine.validate import validate_graph
from src.studio.repository import StudioRepository
from src.studio.service import default_registry, validate_and_run

router = APIRouter(prefix="/studio", tags=["Studio"])

# R1: a process-wide stub registry. R6 replaces this with the real component set.
_REGISTRY = default_registry()


class GraphBody(BaseModel):
    graph: dict[str, Any]
    initial_input: Any = None
    # Optional per-node mocked outputs: {node_id: value}. A pinned node returns the
    # value without executing (debug / iterate downstream without re-running upstream).
    pins: dict[str, Any] | None = None


class SaveWorkflowBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    graph: dict[str, Any]


class ComposeBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


class TriggerBody(BaseModel):
    type: Literal["manual", "schedule", "webhook"] = "manual"
    interval_seconds: int | None = Field(default=None, ge=60)  # for schedule (min 1 min)
    enabled: bool = False


@router.get("/components")
async def list_components() -> dict[str, Any]:
    """The component catalog (manifests) — drives the canvas palette + AI catalog."""
    return {"components": _REGISTRY.catalog()}


@router.post("/validate")
async def validate(body: GraphBody) -> dict[str, Any]:
    """Validate a workflow graph without running it."""
    graph = WorkflowGraph.model_validate(body.graph)
    errors = [e.model_dump() for e in validate_graph(graph, _REGISTRY)]
    return {"valid": not errors, "errors": errors}


@router.post("/run")
async def run_inline(body: GraphBody) -> dict[str, Any]:
    """Validate + run a graph inline (no persistence) — for quick iteration."""
    return await validate_and_run(
        body.graph, _REGISTRY, initial_input=body.initial_input, pins=body.pins
    )


@router.post("/compose")
async def compose_workflow(
    body: ComposeBody,
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> ComposeResult:
    """AI composer: natural language → a validated workflow graph (author, not runtime).

    The LLM emits a graph constrained to the real component catalog; it is run through
    the same validator as the canvas, with a bounded repair loop. The returned graph
    (valid or best-effort) is for human review on the canvas — nothing is executed.
    """
    return await ai_compose(body.prompt, _REGISTRY)


@router.post("/workflows", status_code=status.HTTP_201_CREATED)
async def save_workflow(
    body: SaveWorkflowBody,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Validate then persist a workflow (+ its first version)."""
    graph = WorkflowGraph.model_validate(body.graph)
    errors = validate_graph(graph, _REGISTRY)
    if errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"errors": [e.model_dump() for e in errors]},
        )
    repo = StudioRepository(session)
    wf, version = await repo.create_workflow(firm_id=firm_id, name=body.name, graph=body.graph)
    return {"id": str(wf.id), "name": wf.name, "version": version.version, "version_id": str(version.id)}


@router.get("/workflows")
async def list_workflows(
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    repo = StudioRepository(session)
    rows = await repo.list_workflows(firm_id)
    return {
        "workflows": [
            {"id": str(w.id), "name": w.name, "current_version_id": str(w.current_version_id) if w.current_version_id else None}
            for w in rows
        ]
    }


@router.get("/workflows/{workflow_id}")
async def get_workflow(
    workflow_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Fetch a saved workflow's current version + its graph (to reopen on the canvas)."""
    repo = StudioRepository(session)
    wf = await repo.get_workflow(firm_id, workflow_id)
    if wf is None or wf.current_version_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workflow not found")
    version = await repo.get_version(wf.current_version_id)
    if version is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workflow version not found")
    return {
        "id": str(wf.id),
        "name": wf.name,
        "version": version.version,
        "graph": version.graph,
    }


@router.post("/workflows/{workflow_id}/run")
async def run_workflow_by_id(
    workflow_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Run a saved workflow's current version and persist the run."""
    repo = StudioRepository(session)
    wf = await repo.get_workflow(firm_id, workflow_id)
    if wf is None or wf.current_version_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workflow not found")
    version = await repo.get_version(wf.current_version_id)
    if version is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workflow version not found")

    run = await repo.create_run(version.id, firm_id)
    result = await validate_and_run(version.graph, _REGISTRY)
    if result["status"] == "invalid":
        await repo.finish_run(run, "error", error="validation failed")
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=result)
    await repo.finish_run(
        run,
        result["status"],
        result=result.get("result"),
        node_trace=result.get("node_trace"),
        error=result.get("error"),
    )
    return {"run_id": str(run.id), **result}


# ── R5: triggers + async (background) runs ────────────────────────────────────
def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@router.put("/workflows/{workflow_id}/trigger")
async def set_workflow_trigger(
    workflow_id: uuid.UUID,
    body: TriggerBody,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Configure how a workflow runs in the background: manual / schedule / webhook."""
    repo = StudioRepository(session)
    wf = await repo.get_workflow(firm_id, workflow_id)
    if wf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workflow not found")

    config: dict[str, Any] = {}
    token: str | None = None
    next_run: datetime | None = None
    if body.type == "schedule":
        interval = body.interval_seconds or 3600
        config = {"interval_seconds": interval}
        next_run = _utcnow() + timedelta(seconds=interval) if body.enabled else None
    elif body.type == "webhook":
        token = wf.webhook_token or uuid.uuid4().hex  # keep an existing token stable

    await repo.set_trigger(
        wf,
        trigger_type=body.type,
        config=config,
        enabled=body.enabled,
        webhook_token=token,
        next_run_at=next_run,
    )
    return {
        "id": str(wf.id),
        "trigger_type": wf.trigger_type,
        "enabled": wf.trigger_enabled,
        "interval_seconds": config.get("interval_seconds"),
        "webhook_url": f"/api/v1/studio/hooks/{token}" if token else None,
    }


@router.post("/workflows/{workflow_id}/enqueue", status_code=status.HTTP_202_ACCEPTED)
async def enqueue_workflow_run(
    workflow_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Queue a background run of the workflow's current version (executed by the worker)."""
    repo = StudioRepository(session)
    wf = await repo.get_workflow(firm_id, workflow_id)
    if wf is None or wf.current_version_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workflow not found")
    run = await repo.enqueue_run(wf.current_version_id, firm_id)
    return {"run_id": str(run.id), "status": run.status}


@router.get("/runs/{run_id}")
async def get_run_status(
    run_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Poll a run's status/result (for async / background runs)."""
    run = await StudioRepository(session).get_run(run_id, firm_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="run not found")
    return {
        "id": str(run.id),
        "status": run.status,
        "result": run.result,
        "node_trace": run.node_trace,
        "error": run.error,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
    }


@router.get("/workflows/{workflow_id}/runs")
async def list_workflow_runs(
    workflow_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_session)],
    firm_id: Annotated[str, Depends(get_current_firm_id)],
) -> dict[str, Any]:
    """Recent run history for a workflow (for the runs list / status polling)."""
    runs = await StudioRepository(session).list_runs(firm_id, workflow_id)
    return {
        "runs": [
            {
                "id": str(r.id),
                "status": r.status,
                "result": r.result,
                "error": r.error,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in runs
        ]
    }


@router.post("/hooks/{token}", status_code=status.HTTP_202_ACCEPTED)
async def trigger_webhook(
    token: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> dict[str, Any]:
    """Inbound webhook — the token IS the credential (no auth header). Queues a run."""
    repo = StudioRepository(session)
    wf = await repo.find_workflow_by_webhook_token(token)
    if (
        wf is None
        or wf.current_version_id is None
        or wf.trigger_type != "webhook"
        or not wf.trigger_enabled
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="no active webhook workflow for this token"
        )
    run = await repo.enqueue_run(wf.current_version_id, wf.firm_id)
    return {"run_id": str(run.id), "status": run.status}
