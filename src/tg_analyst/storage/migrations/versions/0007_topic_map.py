"""topic map coordinates

Revision ID: 0007_topic_map
Revises: 0006_context_topics
Create Date: 2026-10-22 19:10:00.000000
"""

import sqlalchemy as sa
from alembic import op

revision = "0007_topic_map"
down_revision = "0006_context_topics"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("context_topics", sa.Column("map_x", sa.Float(), nullable=True))
    op.add_column("context_topics", sa.Column("map_y", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("context_topics", "map_y")
    op.drop_column("context_topics", "map_x")
