"""phase7a time series approval kinds

Adds the Time-Series Lead Agent's approval kinds: ts_review, ts_cleaning_plan, ts_training_plan.

Revision ID: 5e2b7c1d9a40
Revises: 9c7f1136b759
Create Date: 2026-12-19 22:30:00.000000
"""
from typing import Sequence, Union

from alembic import op


revision: str = '5e2b7c1d9a40'
down_revision: Union[str, None] = '9c7f1136b759'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = "kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan')"
NEW = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan')")


def upgrade() -> None:
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", NEW)


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE kind LIKE 'ts\\_%'")
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", OLD)
