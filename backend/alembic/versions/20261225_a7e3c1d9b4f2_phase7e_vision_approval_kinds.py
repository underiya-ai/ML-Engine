"""phase7e vision approval kinds

Adds the Vision Lead Agent's approval kinds: vision_review, vision_training_plan, vision_clusters.

Revision ID: a7e3c1d9b4f2
Revises: f25f9149bb22
Create Date: 2026-12-25 12:00:00.000000
"""
from typing import Sequence, Union

from alembic import op


revision: str = 'a7e3c1d9b4f2'
down_revision: Union[str, None] = 'f25f9149bb22'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics', "
       "'graph_review', 'graph_prep_plan', 'graph_training_plan', 'graph_communities')")
NEW = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics', "
       "'graph_review', 'graph_prep_plan', 'graph_training_plan', 'graph_communities', "
       "'vision_review', 'vision_training_plan', 'vision_clusters')")


def upgrade() -> None:
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", NEW)


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE kind LIKE 'vision\\_%'")
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", OLD)
