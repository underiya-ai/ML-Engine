"""
Whether agents may send samples of a workspace's data to the LLM provider.

Read from the database every time (not cached in the workflow state), so an admin who turns
sharing off stops it for running workflows too.
"""

import uuid

from sqlalchemy import select

from app.db.session import get_sessionmaker
from app.models import Workflow, Workspace


def llm_data_sharing(state) -> bool:
    with get_sessionmaker()() as db:
        allowed = db.scalar(select(Workspace.llm_data_sharing)
                            .join(Workflow, Workflow.workspace_id == Workspace.id)
                            .where(Workflow.id == uuid.UUID(state.workflow_id)))
    return bool(allowed)


SHARING_OFF = ("Sending data samples to the AI provider is off for this workspace (an admin can turn on "
               "'AI data sharing' under the workspace name). Only column names, statistics and top words are used.")
