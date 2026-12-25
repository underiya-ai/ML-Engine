"""API keys limited to one model

Revision ID: c7f3a9d2e5b1
Revises: b4d2e8f1c6a3
Create Date: 2026-12-26
"""

import sqlalchemy as sa
from alembic import op

revision = "c7f3a9d2e5b1"
down_revision = "b4d2e8f1c6a3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # NULL = every model of the workspace (keys made before this change keep working as before).
    # A key for one model goes away with that model.
    op.add_column("api_keys", sa.Column("model_id", sa.Uuid(), nullable=True))
    op.create_foreign_key("fk_api_keys_model_id_registered_models", "api_keys", "registered_models",
                          ["model_id"], ["id"], ondelete="CASCADE")
    op.create_index("ix_api_keys_model_id", "api_keys", ["model_id"])


def downgrade() -> None:
    op.drop_index("ix_api_keys_model_id", table_name="api_keys")
    op.drop_constraint("fk_api_keys_model_id_registered_models", "api_keys", type_="foreignkey")
    op.drop_column("api_keys", "model_id")
