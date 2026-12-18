import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.common import ORMModel


class DatasetOut(ORMModel):
    id: uuid.UUID
    workspace_id: uuid.UUID
    project_id: uuid.UUID | None
    name: str
    size_bytes: int
    rows: int | None
    columns: int | None
    created_by: uuid.UUID | None
    created_at: datetime


class WorkflowListItem(ORMModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    type: str
    status: str
    current_step: str | None
    error: str | None
    created_at: datetime
    completed_at: datetime | None


class StartWorkflowRequest(BaseModel):
    dataset_id: uuid.UUID


class ResumeWorkflowRequest(BaseModel):
    selected_columns_to_remove: list[str] = Field(default_factory=list, max_length=5000)
