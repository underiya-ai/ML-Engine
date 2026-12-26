"""Phase 10: local runners and their search tasks

Revision ID: e5a1c7b3d9f2
Revises: d8e4b2a7f9c3
Create Date: 2026-12-27
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "e5a1c7b3d9f2"
down_revision = "d8e4b2a7f9c3"
branch_labels = None
depends_on = None


def _timestamps():
    return [sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)]


def upgrade() -> None:
    op.create_table(
        "compute_runners",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), sa.ForeignKey(
            "organizations.id", ondelete="CASCADE", name=op.f("fk_compute_runners_organization_id_organizations")),
            nullable=False),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey(
            "users.id", ondelete="CASCADE", name=op.f("fk_compute_runners_user_id_users")), nullable=False),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("token_prefix", sa.String(16), nullable=False),
        sa.Column("info", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("last_seen_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        *_timestamps(),
        sa.UniqueConstraint("token_hash", name=op.f("uq_compute_runners_token_hash")),
    )
    op.create_index("ix_compute_runners_organization_id", "compute_runners", ["organization_id"])
    op.create_index("ix_compute_runners_user_id", "compute_runners", ["user_id"])

    op.create_table(
        "runner_tasks",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), sa.ForeignKey(
            "organizations.id", ondelete="CASCADE", name=op.f("fk_runner_tasks_organization_id_organizations")),
            nullable=False),
        sa.Column("workflow_id", sa.Uuid(), sa.ForeignKey(
            "workflows.id", ondelete="CASCADE", name=op.f("fk_runner_tasks_workflow_id_workflows")), nullable=False),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey(
            "users.id", ondelete="CASCADE", name=op.f("fk_runner_tasks_user_id_users")), nullable=False),
        sa.Column("runner_id", sa.Uuid(), sa.ForeignKey(
            "compute_runners.id", ondelete="SET NULL", name=op.f("fk_runner_tasks_runner_id_compute_runners"))),
        sa.Column("target", sa.String(40), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="queued"),
        sa.Column("spec", postgresql.JSONB(), nullable=False),
        sa.Column("data_key", sa.String(500), nullable=False),
        sa.Column("results", postgresql.JSONB()),
        sa.Column("error", sa.String(1000)),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        *_timestamps(),
        sa.UniqueConstraint("workflow_id", "target", name=op.f("uq_runner_tasks_workflow_target")),
        sa.CheckConstraint("status IN ('queued', 'running', 'done', 'failed', 'cancelled')",
                           name=op.f("ck_runner_tasks_status_valid")),
    )
    op.create_index("ix_runner_tasks_organization_id", "runner_tasks", ["organization_id"])
    op.create_index("ix_runner_tasks_workflow_id", "runner_tasks", ["workflow_id"])
    op.create_index("ix_runner_tasks_user_id", "runner_tasks", ["user_id"])


def downgrade() -> None:
    op.drop_table("runner_tasks")
    op.drop_table("compute_runners")
