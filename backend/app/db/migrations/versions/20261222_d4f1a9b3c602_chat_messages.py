"""chat_messages: the Assistant's conversations (living dataset)

Revision ID: d4f1a9b3c602
Revises: c3e8a5f17b20
Create Date: 2026-12-22 18:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'd4f1a9b3c602'
down_revision: Union[str, Sequence[str], None] = 'c3e8a5f17b20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """One row per message: who wrote it, the text, the cited papers and the tool calls of the turn."""
    op.create_table(
        'chat_messages',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('role', sa.String(length=10), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('cited_ids', postgresql.ARRAY(sa.Integer()), server_default='{}', nullable=False),
        sa.Column('tools_used', postgresql.JSONB(astext_type=sa.Text()), server_default='[]', nullable=False),
        sa.Column('mode', sa.String(length=20), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint("role IN ('user', 'assistant')", name='role_allowed'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('chat_messages_user_created', 'chat_messages', ['user_id', 'created_at'])


def downgrade() -> None:
    op.drop_index('chat_messages_user_created', table_name='chat_messages')
    op.drop_table('chat_messages')
