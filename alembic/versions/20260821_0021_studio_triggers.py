"""studio workflow triggers + async runs — PRISM Studio R5 (real-time)

Revision ID: 0021_studio_triggers
Revises: 0020_studio_workflows
Create Date: 2026-08-21

Adds trigger config to studio_workflows (manual / schedule / webhook) so a workflow
can run in the background on a schedule or an inbound webhook. Runs are executed
asynchronously by the Studio worker (DB-poll + SKIP-LOCKED, mirroring the portfolio
backtest worker); the ``studio_workflow_runs.status`` gains a "queued" value (no
schema change — it's a free-text status column).
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0021_studio_triggers"
down_revision: str | None = "0020_studio_workflows"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "studio_workflows",
        sa.Column("trigger_type", sa.String(length=16), server_default="manual", nullable=False),
    )
    op.add_column(
        "studio_workflows",
        sa.Column(
            "trigger_config",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="{}",
            nullable=False,
        ),
    )
    op.add_column(
        "studio_workflows",
        sa.Column("trigger_enabled", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.add_column(
        "studio_workflows",
        sa.Column("webhook_token", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "studio_workflows",
        sa.Column("schedule_next_run_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_unique_constraint(
        "uq_studio_workflows_webhook_token", "studio_workflows", ["webhook_token"]
    )
    # Worker scan: due scheduled workflows.
    op.create_index(
        "ix_studio_workflows_schedule_next_run_at",
        "studio_workflows",
        ["schedule_next_run_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_studio_workflows_schedule_next_run_at", table_name="studio_workflows")
    op.drop_constraint("uq_studio_workflows_webhook_token", "studio_workflows", type_="unique")
    op.drop_column("studio_workflows", "schedule_next_run_at")
    op.drop_column("studio_workflows", "webhook_token")
    op.drop_column("studio_workflows", "trigger_enabled")
    op.drop_column("studio_workflows", "trigger_config")
    op.drop_column("studio_workflows", "trigger_type")
