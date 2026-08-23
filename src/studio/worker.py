"""PRISM Studio worker — executes workflow runs asynchronously (R5, real-time).

Mirrors the portfolio backtest worker (`src/portfolio/worker.py`): a DB-poll loop
that (1) requeues stale runs (crash recovery), (2) enqueues due scheduled workflows,
and (3) drains the queued runs — claiming each with ``FOR UPDATE SKIP LOCKED`` so
multiple workers are safe. Run as its own process: ``python -m src.studio.worker``.

Durability model (industrial / queue-style): runs are DB rows; a crash mid-run leaves
a "running" row that ``reclaim_stale_runs`` requeues (at-least-once) — so components
with side-effects must be idempotent. (ADK graph-level mid-run resume via
ResumabilityConfig is a future refinement layered on top.)
"""

from __future__ import annotations

import asyncio
import logging

from src.core.database import session_scope

from .components.registry import ComponentRegistry
from .engine.graph import WorkflowGraph
from .engine.run import run_workflow
from .models import RUN_ERROR, StudioWorkflowRun
from .repository import StudioRepository
from .service import default_registry

log = logging.getLogger(__name__)

POLL_INTERVAL_S = 2.0
STALE_TIMEOUT_S = 1800  # 30 min — a run stuck 'running' longer is presumed dead


async def execute_run(session, registry: ComponentRegistry, run: StudioWorkflowRun) -> None:
    """Execute one claimed run: load its version's graph, run it, persist the result."""
    repo = StudioRepository(session)
    version = await repo.get_version(run.workflow_version_id)
    if version is None:
        await repo.finish_run(run, RUN_ERROR, error="workflow version not found")
        return
    try:
        graph = WorkflowGraph.model_validate(version.graph)
        result = await run_workflow(graph, registry)
        await repo.finish_run(
            run,
            result.status,
            result=result.result,
            node_trace=[t.model_dump() for t in result.node_trace],
            error=result.error,
        )
    except Exception as exc:  # noqa: BLE001 — orchestration boundary
        await repo.finish_run(run, RUN_ERROR, error=f"{type(exc).__name__}: {exc}")


async def enqueue_due_schedules(session) -> int:
    """Enqueue a run for each scheduled workflow whose time has come; advance its clock."""
    repo = StudioRepository(session)
    due = await repo.due_scheduled_workflows()
    count = 0
    for wf in due:
        if wf.current_version_id is None:
            continue
        await repo.enqueue_run(wf.current_version_id, wf.firm_id)
        interval = int((wf.trigger_config or {}).get("interval_seconds", 3600))
        await repo.bump_schedule(wf, interval)
        count += 1
    return count


async def process_one(session, registry: ComponentRegistry) -> bool:
    """Claim and execute a single queued run. Returns False when the queue is empty."""
    run = await StudioRepository(session).claim_next_queued_run()
    if run is None:
        return False
    await execute_run(session, registry, run)
    return True


async def tick(registry: ComponentRegistry) -> None:
    """One worker iteration: reclaim stale → enqueue due schedules → drain the queue."""
    async with session_scope() as session:
        await StudioRepository(session).reclaim_stale_runs(STALE_TIMEOUT_S)
    async with session_scope() as session:
        n = await enqueue_due_schedules(session)
        if n:
            log.info("studio worker: enqueued %d scheduled run(s)", n)
    while True:
        async with session_scope() as session:
            did_work = await process_one(session, registry)
        if not did_work:
            break


async def run_loop() -> None:
    registry = default_registry()
    log.info("PRISM Studio worker started (poll=%.1fs)", POLL_INTERVAL_S)
    while True:
        try:
            await tick(registry)
        except Exception:  # noqa: BLE001 — keep the loop alive across transient errors
            log.exception("studio worker tick failed")
        await asyncio.sleep(POLL_INTERVAL_S)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_loop())


if __name__ == "__main__":
    main()
