"""Persistence helpers for PRISM Studio workflows, versions, and runs.

All reads/writes are firm-scoped. R1 keeps this minimal: create a workflow (+ its
first version), list a firm's workflows, load a version, and open/close a run row.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .models import (
    RUN_QUEUED,
    RUN_RUNNING,
    TRIGGER_SCHEDULE,
    StudioWorkflow,
    StudioWorkflowRun,
    StudioWorkflowVersion,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class StudioRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_workflow(
        self, firm_id: str, name: str, graph: dict[str, Any], created_by: uuid.UUID | None = None
    ) -> tuple[StudioWorkflow, StudioWorkflowVersion]:
        wf = StudioWorkflow(firm_id=firm_id, name=name, created_by=created_by)
        self.session.add(wf)
        await self.session.flush()  # populate wf.id
        version = StudioWorkflowVersion(
            workflow_id=wf.id, version=1, graph=graph, created_by=created_by
        )
        self.session.add(version)
        await self.session.flush()  # populate version.id
        wf.current_version_id = version.id
        await self.session.commit()
        return wf, version

    async def list_workflows(self, firm_id: str) -> list[StudioWorkflow]:
        res = await self.session.execute(
            select(StudioWorkflow)
            .where(StudioWorkflow.firm_id == firm_id)
            .order_by(StudioWorkflow.updated_at.desc())
        )
        return list(res.scalars())

    async def get_workflow(self, firm_id: str, workflow_id: uuid.UUID) -> StudioWorkflow | None:
        res = await self.session.execute(
            select(StudioWorkflow).where(
                StudioWorkflow.firm_id == firm_id, StudioWorkflow.id == workflow_id
            )
        )
        return res.scalar_one_or_none()

    async def get_version(self, version_id: uuid.UUID) -> StudioWorkflowVersion | None:
        res = await self.session.execute(
            select(StudioWorkflowVersion).where(StudioWorkflowVersion.id == version_id)
        )
        return res.scalar_one_or_none()

    async def create_run(self, version_id: uuid.UUID, firm_id: str) -> StudioWorkflowRun:
        run = StudioWorkflowRun(
            workflow_version_id=version_id,
            firm_id=firm_id,
            status=RUN_RUNNING,
            started_at=_utcnow(),
        )
        self.session.add(run)
        await self.session.commit()
        return run

    async def finish_run(
        self,
        run: StudioWorkflowRun,
        status: str,
        result: Any = None,
        node_trace: list | None = None,
        error: str | None = None,
    ) -> StudioWorkflowRun:
        run.status = status
        run.result = result
        run.node_trace = node_trace or []
        run.error = error
        run.finished_at = _utcnow()
        await self.session.commit()
        return run

    # ── R5: async run queue + triggers ────────────────────────────────────────
    async def enqueue_run(self, version_id: uuid.UUID, firm_id: str) -> StudioWorkflowRun:
        """Create a run in the queue for the worker to pick up (background execution)."""
        run = StudioWorkflowRun(
            workflow_version_id=version_id, firm_id=firm_id, status=RUN_QUEUED
        )
        self.session.add(run)
        await self.session.commit()
        return run

    async def get_run(self, run_id: uuid.UUID, firm_id: str) -> StudioWorkflowRun | None:
        res = await self.session.execute(
            select(StudioWorkflowRun).where(
                StudioWorkflowRun.id == run_id, StudioWorkflowRun.firm_id == firm_id
            )
        )
        return res.scalar_one_or_none()

    async def list_runs(
        self, firm_id: str, workflow_id: uuid.UUID, limit: int = 20
    ) -> list[StudioWorkflowRun]:
        """Recent runs for a workflow (across its versions), newest first."""
        res = await self.session.execute(
            select(StudioWorkflowRun)
            .join(
                StudioWorkflowVersion,
                StudioWorkflowRun.workflow_version_id == StudioWorkflowVersion.id,
            )
            .where(
                StudioWorkflowVersion.workflow_id == workflow_id,
                StudioWorkflowRun.firm_id == firm_id,
            )
            .order_by(StudioWorkflowRun.created_at.desc())
            .limit(limit)
        )
        return list(res.scalars())

    async def find_workflow_by_webhook_token(self, token: str) -> StudioWorkflow | None:
        res = await self.session.execute(
            select(StudioWorkflow).where(StudioWorkflow.webhook_token == token)
        )
        return res.scalar_one_or_none()

    async def set_trigger(
        self,
        wf: StudioWorkflow,
        *,
        trigger_type: str,
        config: dict[str, Any],
        enabled: bool,
        webhook_token: str | None,
        next_run_at: datetime | None,
    ) -> StudioWorkflow:
        wf.trigger_type = trigger_type
        wf.trigger_config = config
        wf.trigger_enabled = enabled
        wf.webhook_token = webhook_token
        wf.schedule_next_run_at = next_run_at
        await self.session.commit()
        return wf

    # worker-level (global, not firm-scoped) --------------------------------------
    async def claim_next_queued_run(self) -> StudioWorkflowRun | None:
        """Atomically claim one queued run (FOR UPDATE SKIP LOCKED), mark it running."""
        res = await self.session.execute(
            select(StudioWorkflowRun)
            .where(StudioWorkflowRun.status == RUN_QUEUED)
            .order_by(StudioWorkflowRun.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        run = res.scalar_one_or_none()
        if run is None:
            return None
        run.status = RUN_RUNNING
        run.started_at = _utcnow()
        await self.session.commit()
        return run

    async def due_scheduled_workflows(self, now: datetime | None = None) -> list[StudioWorkflow]:
        now = now or _utcnow()
        res = await self.session.execute(
            select(StudioWorkflow).where(
                StudioWorkflow.trigger_type == TRIGGER_SCHEDULE,
                StudioWorkflow.trigger_enabled.is_(True),
                StudioWorkflow.schedule_next_run_at.is_not(None),
                StudioWorkflow.schedule_next_run_at <= now,
            )
        )
        return list(res.scalars())

    async def bump_schedule(
        self, wf: StudioWorkflow, interval_seconds: int, now: datetime | None = None
    ) -> None:
        base = now or _utcnow()
        wf.schedule_next_run_at = base + timedelta(seconds=max(1, interval_seconds))
        await self.session.commit()

    async def reclaim_stale_runs(self, older_than_seconds: int = 1800) -> int:
        """Requeue runs stuck in 'running' past the timeout (crash recovery — at-least-once)."""
        cutoff = _utcnow() - timedelta(seconds=older_than_seconds)
        res = await self.session.execute(
            update(StudioWorkflowRun)
            .where(StudioWorkflowRun.status == RUN_RUNNING, StudioWorkflowRun.started_at < cutoff)
            .values(status=RUN_QUEUED, started_at=None)
            .returning(StudioWorkflowRun.id)
        )
        await self.session.commit()
        return len(res.all())
