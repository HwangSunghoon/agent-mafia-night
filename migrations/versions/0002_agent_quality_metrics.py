"""Add structured-agent quality metrics to LLM calls."""

from alembic import op
import sqlalchemy as sa


revision = "0002_agent_quality_metrics"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("llm_calls", sa.Column("prompt_version", sa.String(40), nullable=False, server_default="v1"))
    op.add_column("llm_calls", sa.Column("validation_retry_count", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("llm_calls", sa.Column("safe_fallback_used", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    op.drop_column("llm_calls", "safe_fallback_used")
    op.drop_column("llm_calls", "validation_retry_count")
    op.drop_column("llm_calls", "prompt_version")
