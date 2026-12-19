"""phase7c nlp approval kinds and workspace llm data sharing

Adds the NLP Lead Agent's approval kinds (nlp_review, nlp_prep_plan, nlp_labeling,
nlp_training_plan, nlp_topics) and workspaces.llm_data_sharing (off by default).

Revision ID: 8b4e2a6c3d71
Revises: 7a3d9e2f1b64
Create Date: 2026-12-20 18:00:00.000000
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '8b4e2a6c3d71'
down_revision: Union[str, None] = '7a3d9e2f1b64'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold')")
NEW = ("kind IN ('review', 'cleaning_plan', 'encoding_plan', 'scaling_plan', 'training_plan', "
       "'ts_review', 'ts_cleaning_plan', 'ts_training_plan', "
       "'anomaly_review', 'anomaly_prep_plan', 'anomaly_training_plan', 'anomaly_threshold', "
       "'nlp_review', 'nlp_prep_plan', 'nlp_labeling', 'nlp_training_plan', 'nlp_topics')")


def upgrade() -> None:
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", NEW)
    op.add_column("workspaces", sa.Column("llm_data_sharing", sa.Boolean(), server_default=sa.false(),
                                          nullable=False))


def downgrade() -> None:
    op.drop_column("workspaces", "llm_data_sharing")
    op.execute("DELETE FROM approval_requests WHERE kind LIKE 'nlp\\_%'")
    op.drop_constraint(op.f("ck_approval_requests_kind_valid"), "approval_requests", type_="check")
    op.create_check_constraint("kind_valid", "approval_requests", OLD)
