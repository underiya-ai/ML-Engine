"""phase7d graph approval kinds

Adds the Graph Lead Agent's approval kinds: graph_review, graph_prep_plan, graph_training_plan,
graph_communities.

Revision ID: 9c5f3b7d2e81
Revises: 8b4e2a6c3d71
Create Date: 2026-12-20 22:00:00.000000
"""
from typing import Sequence, Union

from alembic import op


revision: str = '9c5f3b7d2e81'
down_revision: Union[str, None] = '8b4e2a6c3d71'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics')")
NEW = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics', "
       "'graph_review', 'graph_prep_plan', 'graph_training_plan', 'graph_communities')")


def upgrade() -> None:
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", NEW)


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE kind LIKE 'graph\\_%'")
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", OLD)
