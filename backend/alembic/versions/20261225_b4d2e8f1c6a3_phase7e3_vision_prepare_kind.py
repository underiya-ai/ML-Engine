"""phase7e3 vision prepare approval kind

Adds the image preparation approval: vision_prepare_plan.

Revision ID: b4d2e8f1c6a3
Revises: a7e3c1d9b4f2
Create Date: 2026-12-25 18:00:00.000000
"""
from typing import Sequence, Union

from alembic import op


revision: str = 'b4d2e8f1c6a3'
down_revision: Union[str, None] = 'a7e3c1d9b4f2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics', "
       "'graph_review', 'graph_prep_plan', 'graph_training_plan', 'graph_communities', "
       "'vision_review', 'vision_training_plan', 'vision_clusters')")
NEW = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics', "
       "'graph_review', 'graph_prep_plan', 'graph_training_plan', 'graph_communities', "
       "'vision_review', 'vision_prepare_plan', 'vision_training_plan', 'vision_clusters')")


def upgrade() -> None:
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", NEW)


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE kind = 'vision_prepare_plan'")
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", OLD)
