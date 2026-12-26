"""Reuse a dataset version when a run produces the same data again

Revision ID: f6b2d8c4e1a7
Revises: e5a1c7b3d9f2
Create Date: 2026-12-27
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "f6b2d8c4e1a7"
down_revision = "e5a1c7b3d9f2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # stage -> id of an existing version this workflow produced again (same parent, same bytes)
    op.add_column("workflows", sa.Column("reused_versions", postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("workflows", "reused_versions")
