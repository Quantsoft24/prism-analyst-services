"""Persistence for PRISM Studio (PRISM primary DB).

Three tables, all firm-scoped by ``firm_id`` (the slug, like ``pb_backtests`` /
``agent_runs``) with a nullable ``created_by`` ready for per-user filtering once auth
populates it:

- ``studio_workflows``          — a saved workflow (points at its current version)
- ``studio_workflow_versions``  — immutable versions (safe edits; graph JSONB)
- ``studio_workflow_runs``      — one execution (status + result + per-node trace)

The workflow graph and the run trace are stored as JSONB — PRISM's own derived
schema, not raw ADK events (migration-safe, mirrors ``agent_runs.result_payload``).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, TimestampMixin, UUIDPKMixin

# workflow-version status
WF_DRAFT = "draft"
WF_PUBLISHED = "published"

# run status
RUN_QUEUED = "queued"  # created, awaiting the async worker (R5)
RUN_RUNNING = "running"
RUN_SUCCESS = "success"
RUN_ERROR = "error"

# trigger type
TRIGGER_MANUAL = "manual"
TRIGGER_SCHEDULE = "schedule"  # trigger_config = {"interval_seconds": int}
TRIGGER_WEBHOOK = "webhook"


class StudioWorkflow(UUIDPKMixin, TimestampMixin, Base):
    """A saved workflow (latest-pointer to its current version)."""

    __tablename__ = "studio_workflows"

    firm_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    # pointer to the current version; plain column (no FK) to avoid a circular
    # workflows <-> versions FK dependency in migrations.
    current_version_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))

    # ── Trigger (R5) — how this workflow runs in the background ──
    trigger_type: Mapped[str] = mapped_column(String(16), nullable=False, server_default=TRIGGER_MANUAL)
    trigger_config: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    trigger_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    webhook_token: Mapped[str | None] = mapped_column(String(64), unique=True)
    schedule_next_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)

    def __repr__(self) -> str:
        return f"<StudioWorkflow {self.id} {self.name!r}>"


class StudioWorkflowVersion(UUIDPKMixin, TimestampMixin, Base):
    """An immutable version of a workflow's graph."""

    __tablename__ = "studio_workflow_versions"

    workflow_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("studio_workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    graph: Mapped[dict] = mapped_column(JSONB, nullable=False)  # nodes + edges
    status: Mapped[str] = mapped_column(String(16), nullable=False, server_default=WF_DRAFT)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    __table_args__ = (
        UniqueConstraint("workflow_id", "version", name="uq_studio_workflow_versions_workflow_id"),
    )

    def __repr__(self) -> str:
        return f"<StudioWorkflowVersion {self.workflow_id} v{self.version}>"


class StudioWorkflowRun(UUIDPKMixin, TimestampMixin, Base):
    """One execution of a workflow version."""

    __tablename__ = "studio_workflow_runs"

    workflow_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("studio_workflow_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    firm_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default=RUN_RUNNING, index=True
    )
    result: Mapped[dict | None] = mapped_column(JSONB)
    node_trace: Mapped[list] = mapped_column(JSONB, nullable=False, server_default="[]")
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    def __repr__(self) -> str:
        return f"<StudioWorkflowRun {self.id} {self.status}>"
