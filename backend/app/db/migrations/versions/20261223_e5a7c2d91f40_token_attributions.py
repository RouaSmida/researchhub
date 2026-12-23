"""token_attributions: cache of Integrated Gradients word attributions per paper pair

Revision ID: e5a7c2d91f40
Revises: d4f1a9b3c602
Create Date: 2026-12-23 12:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'e5a7c2d91f40'
down_revision: Union[str, Sequence[str], None] = 'd4f1a9b3c602'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """One row per (recommended paper, library paper): the attribution result as JSON."""
    op.create_table(
        'token_attributions',
        sa.Column('paper_id', sa.Integer(), nullable=False),
        sa.Column('library_paper_id', sa.Integer(), nullable=False),
        sa.Column('result', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('seconds', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['paper_id'], ['papers.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['library_paper_id'], ['papers.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('paper_id', 'library_paper_id'),
    )


def downgrade() -> None:
    op.drop_table('token_attributions')
