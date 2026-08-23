"""studio_workflows / _versions / _runs — PRISM Studio R1 skeleton

Revision ID: 0020_studio_workflows
Revises: 0019_chat_share
Create Date: 2026-08-21
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0020_studio_workflows"
down_revision: str | None = "0019_chat_share"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "studio_workflows",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("firm_id", sa.String(length=64), nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("current_version_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_studio_workflows_firm_id", "studio_workflows", ["firm_id"])

    op.create_table(
        "studio_workflow_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("workflow_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("graph", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.String(length=16), server_default="draft", nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["workflow_id"], ["studio_workflows.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("workflow_id", "version", name="uq_studio_workflow_versions_workflow_id"),
    )
    op.create_index("ix_studio_workflow_versions_workflow_id", "studio_workflow_versions", ["workflow_id"])

    op.create_table(
        "studio_workflow_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("workflow_version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("firm_id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), server_default="running", nullable=False),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("node_trace", postgresql.JSONB(astext_type=sa.Text()), server_default="[]", nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["workflow_version_id"], ["studio_workflow_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_studio_workflow_runs_workflow_version_id", "studio_workflow_runs", ["workflow_version_id"])
    op.create_index("ix_studio_workflow_runs_firm_id", "studio_workflow_runs", ["firm_id"])
    op.create_index("ix_studio_workflow_runs_status", "studio_workflow_runs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_studio_workflow_runs_status", table_name="studio_workflow_runs")
    op.drop_index("ix_studio_workflow_runs_firm_id", table_name="studio_workflow_runs")
    op.drop_index("ix_studio_workflow_runs_workflow_version_id", table_name="studio_workflow_runs")
    op.drop_table("studio_workflow_runs")
    op.drop_index("ix_studio_workflow_versions_workflow_id", table_name="studio_workflow_versions")
    op.drop_table("studio_workflow_versions")
    op.drop_index("ix_studio_workflows_firm_id", table_name="studio_workflows")
    op.drop_table("studio_workflows")
