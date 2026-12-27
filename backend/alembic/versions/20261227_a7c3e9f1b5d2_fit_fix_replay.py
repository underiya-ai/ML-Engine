"""Fix & retrain: a run that repeats another run's answers with corrected model settings

Revision ID: a7c3e9f1b5d2
Revises: f6b2d8c4e1a7
Create Date: 2026-12-27
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "a7c3e9f1b5d2"
down_revision = "f6b2d8c4e1a7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workflows", sa.Column("replay", postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("workflows", "replay")
