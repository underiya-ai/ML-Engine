"""Phase 9: account approval, email tokens, job queues, worker heartbeats, prediction samples

Revision ID: d8e4b2a7f9c3
Revises: c7f3a9d2e5b1
Create Date: 2026-12-26
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d8e4b2a7f9c3"
down_revision = "c7f3a9d2e5b1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Accounts: existing users stay approved; the oldest account runs the platform
    op.add_column("users", sa.Column("approval_status", sa.String(20), server_default="approved", nullable=False))
    op.add_column("users", sa.Column("is_platform_admin", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.create_check_constraint(op.f("ck_users_approval_status_valid"), "users",
                               "approval_status IN ('approved', 'pending', 'rejected')")
    op.execute("UPDATE users SET is_platform_admin = true "
               "WHERE id = (SELECT id FROM users ORDER BY created_at, id LIMIT 1)")

    op.create_table(
        "account_tokens",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("purpose", sa.String(20), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE",
                                                      name=op.f("fk_account_tokens_user_id_users"))),
        sa.Column("organization_id", sa.Uuid(), sa.ForeignKey("organizations.id", ondelete="CASCADE",
                                                              name=op.f("fk_account_tokens_organization_id_organizations"))),
        sa.Column("role", sa.String(20)),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL",
                                                         name=op.f("fk_account_tokens_created_by_users"))),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("purpose IN ('password_reset', 'invite')", name=op.f("ck_account_tokens_purpose_valid")),
        sa.UniqueConstraint("token_hash", name=op.f("uq_account_tokens_token_hash")),
    )
    op.create_index("ix_account_tokens_email", "account_tokens", ["email"])
    op.create_index("ix_account_tokens_user_id", "account_tokens", ["user_id"])
    op.create_index("ix_account_tokens_organization_id", "account_tokens", ["organization_id"])

    # Jobs: profile jobs, a queue for remote-GPU-only runs, priority
    op.drop_constraint(op.f("ck_jobs_kind_valid"), "jobs", type_="check")
    op.create_check_constraint(op.f("ck_jobs_kind_valid"), "jobs", "kind IN ('workflow_run', 'profile')")
    op.add_column("jobs", sa.Column("queue", sa.String(20), server_default="default", nullable=False))
    op.add_column("jobs", sa.Column("priority", sa.Integer(), server_default="100", nullable=False))
    op.create_check_constraint(op.f("ck_jobs_queue_valid"), "jobs", "queue IN ('default', 'remote')")

    op.create_table(
        "worker_heartbeats",
        sa.Column("worker_id", sa.String(120), primary_key=True),
        sa.Column("queue", sa.String(20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("job_id", sa.Uuid()),
    )
    op.create_index("ix_worker_heartbeats_seen_at", "worker_heartbeats", ["seen_at"])

    # Model monitoring
    op.add_column("workspaces", sa.Column("log_prediction_inputs", sa.Boolean(), server_default=sa.false(),
                                          nullable=False))
    op.create_table(
        "prediction_samples",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), sa.ForeignKey(
            "organizations.id", ondelete="CASCADE", name=op.f("fk_prediction_samples_organization_id_organizations")),
            nullable=False),
        sa.Column("model_id", sa.Uuid(), sa.ForeignKey(
            "registered_models.id", ondelete="CASCADE", name=op.f("fk_prediction_samples_model_id_registered_models")),
            nullable=False),
        sa.Column("record", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_prediction_samples_organization_id", "prediction_samples", ["organization_id"])
    op.create_index("ix_prediction_samples_model_id", "prediction_samples", ["model_id"])
    op.create_index("ix_prediction_samples_model_created", "prediction_samples", ["model_id", "created_at"])

    # API key limits count recent requests per key
    op.create_index("ix_prediction_requests_key_created", "prediction_requests", ["api_key_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_prediction_requests_key_created", table_name="prediction_requests")
    op.drop_table("prediction_samples")
    op.drop_column("workspaces", "log_prediction_inputs")
    op.drop_table("worker_heartbeats")
    op.drop_constraint(op.f("ck_jobs_queue_valid"), "jobs", type_="check")
    op.drop_column("jobs", "priority")
    op.drop_column("jobs", "queue")
    op.execute("DELETE FROM jobs WHERE kind = 'profile'")
    op.drop_constraint(op.f("ck_jobs_kind_valid"), "jobs", type_="check")
    op.create_check_constraint(op.f("ck_jobs_kind_valid"), "jobs", "kind IN ('workflow_run')")
    op.drop_table("account_tokens")
    op.drop_constraint(op.f("ck_users_approval_status_valid"), "users", type_="check")
    op.drop_column("users", "is_platform_admin")
    op.drop_column("users", "approval_status")
