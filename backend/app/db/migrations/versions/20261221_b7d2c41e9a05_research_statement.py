"""research statement on users

Revision ID: b7d2c41e9a05
Revises: faf194dfd78a
Create Date: 2026-12-21 13:10:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7d2c41e9a05'
down_revision: Union[str, Sequence[str], None] = 'faf194dfd78a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """One sentence about the user's research, written at onboarding (cold start)."""
    op.add_column('users', sa.Column('research_statement', sa.String(length=500), nullable=True))


def downgrade() -> None:
    op.drop_column('users', 'research_statement')
