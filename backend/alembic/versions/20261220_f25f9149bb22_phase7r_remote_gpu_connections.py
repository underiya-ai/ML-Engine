"""phase7r remote gpu connections

Each user's own remote GPU account (Kaggle), with a DPAPI-encrypted token, and the
workspace switch that allows training on it (off by default).

Revision ID: f25f9149bb22
Revises: 9c5f3b7d2e81
Create Date: 2026-12-20 12:16:30.298502
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'f25f9149bb22'
down_revision: Union[str, None] = '9c5f3b7d2e81'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table('compute_connections',
    sa.Column('organization_id', sa.Uuid(), nullable=False),
    sa.Column('user_id', sa.Uuid(), nullable=False),
    sa.Column('provider', sa.String(length=20), nullable=False),
    sa.Column('external_username', sa.String(length=120), nullable=False),
    sa.Column('token_kind', sa.String(length=20), nullable=False),
    sa.Column('token_encrypted', sa.LargeBinary(), nullable=False),
    sa.Column('verified_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_error', sa.String(length=500), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("provider IN ('kaggle')", name=op.f('ck_compute_connections_provider_valid')),
    sa.CheckConstraint("token_kind IN ('api_token', 'legacy_key')", name=op.f('ck_compute_connections_token_kind_valid')),
    sa.ForeignKeyConstraint(['organization_id'], ['organizations.id'], name=op.f('fk_compute_connections_organization_id_organizations'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], name=op.f('fk_compute_connections_user_id_users'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_compute_connections')),
    sa.UniqueConstraint('organization_id', 'user_id', 'provider', name='uq_compute_connections_user_provider')
    )
    op.create_index(op.f('ix_compute_connections_organization_id'), 'compute_connections', ['organization_id'], unique=False)
    op.create_index(op.f('ix_compute_connections_user_id'), 'compute_connections', ['user_id'], unique=False)
    op.add_column('workspaces', sa.Column('remote_compute', sa.Boolean(), server_default=sa.text('false'), nullable=False))


def downgrade() -> None:
    op.drop_column('workspaces', 'remote_compute')
    op.drop_index(op.f('ix_compute_connections_user_id'), table_name='compute_connections')
    op.drop_index(op.f('ix_compute_connections_organization_id'), table_name='compute_connections')
    op.drop_table('compute_connections')
