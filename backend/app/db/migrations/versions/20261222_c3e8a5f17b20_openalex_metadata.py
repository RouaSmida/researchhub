"""OpenAlex metadata: doi, venue_type, topic_source and fine topic on papers; directed citations table

Revision ID: c3e8a5f17b20
Revises: b7d2c41e9a05
Create Date: 2026-12-22 12:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c3e8a5f17b20'
down_revision: Union[str, Sequence[str], None] = 'b7d2c41e9a05'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Columns filled by pipeline/seed_db.py from data/enriched/openalex.parquet (all nullable)."""
    op.add_column('papers', sa.Column('doi', sa.String(length=200), nullable=True))
    op.add_column('papers', sa.Column('venue_type', sa.String(length=50), nullable=True))
    # Where the paper's engine topic comes from: "openalex" (given), "inferred" (SPECTER2 neighbours), "kmeans".
    op.add_column('papers', sa.Column('topic_source', sa.String(length=20), nullable=True))
    op.add_column('papers', sa.Column('openalex_topic_node_id', sa.Integer(), nullable=True))
    op.create_foreign_key('papers_openalex_topic_node_id_fkey', 'papers', 'taxonomy_nodes',
                          ['openalex_topic_node_id'], ['id'], ondelete='SET NULL')
    op.create_table(
        'citations',
        sa.Column('citing_id', sa.Integer(), nullable=False),
        sa.Column('cited_id', sa.Integer(), nullable=False),
        sa.Column('source', sa.String(length=20), nullable=False, server_default='openalex'),
        sa.ForeignKeyConstraint(['citing_id'], ['papers.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['cited_id'], ['papers.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('citing_id', 'cited_id'),
    )
    op.create_index('ix_citations_cited', 'citations', ['cited_id'])


def downgrade() -> None:
    op.drop_index('ix_citations_cited', table_name='citations')
    op.drop_table('citations')
    op.drop_constraint('papers_openalex_topic_node_id_fkey', 'papers', type_='foreignkey')
    for column in ('openalex_topic_node_id', 'topic_source', 'venue_type', 'doi'):
        op.drop_column('papers', column)
