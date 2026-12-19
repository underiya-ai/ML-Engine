"""phase7b anomaly approval kinds

Adds the Anomaly Detection Lead Agent's approval kinds: anomaly_review, anomaly_prep_plan,
anomaly_training_plan, anomaly_threshold.

Revision ID: 7a3d9e2f1b64
Revises: 5e2b7c1d9a40
Create Date: 2026-12-20 10:00:00.000000
"""
from typing import Sequence, Union

from alembic import op


revision: str = '7a3d9e2f1b64'
down_revision: Union[str, None] = '5e2b7c1d9a40'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan')")
NEW = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold')")


def upgrade() -> None:
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", NEW)


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE kind LIKE 'anomaly\\_%'")
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", OLD)
