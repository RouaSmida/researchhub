"""papers.venue_rank and venue_rank_source: CORE / SCImago venue quality

Revision ID: f6b9d3e47a21
Revises: e5a7c2d91f40
Create Date: 2026-12-23 14:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f6b9d3e47a21'
down_revision: Union[str, Sequence[str], None] = 'e5a7c2d91f40'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Nullable: a paper without a matched, ranked venue keeps NULL and shows no badge."""
    op.add_column('papers', sa.Column('venue_rank', sa.String(length=4), nullable=True))
    op.add_column('papers', sa.Column('venue_rank_source', sa.String(length=40), nullable=True))


def downgrade() -> None:
    op.drop_column('papers', 'venue_rank_source')
    op.drop_column('papers', 'venue_rank')
