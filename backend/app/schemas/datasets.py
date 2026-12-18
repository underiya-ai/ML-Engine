import uuid
from datetime import datetime

from typing import Literal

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
    latest_version: int
    created_by: uuid.UUID | None
    created_at: datetime


class DatasetVersionOut(ORMModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    version: int
    parent_version_id: uuid.UUID | None
    created_by_workflow_id: uuid.UUID | None
    source: str
    label: str
    format: str
    encoding: str | None
    size_bytes: int
    sha256: str | None
    rows: int | None
    columns: int | None
    schema_: list[dict] | None = Field(default=None, validation_alias="schema", serialization_alias="schema")
    created_at: datetime


class DuplicateOf(BaseModel):
    dataset_id: uuid.UUID
    version: int


class DatasetUploadOut(DatasetOut):
    version: DatasetVersionOut
    duplicate_of: DuplicateOf | None = None


class ProfileOut(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    version: int
    kind: str
    target: str | None
    status: str
    analyzer_version: int
    computed_at: datetime | None
    error: str | None
    result: dict | None


class RefreshProfileRequest(BaseModel):
    kind: Literal["eda", "quality", "insights", "report"]
    target: str | None = Field(default=None, max_length=255)


class WorkflowListItem(ORMModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    dataset_version_id: uuid.UUID
    type: str
    status: str
    current_step: str | None
    error: str | None
    created_at: datetime
    completed_at: datetime | None


class StartWorkflowRequest(BaseModel):
    dataset_id: uuid.UUID
    version: int | None = Field(default=None, ge=1)  # None -> latest version


class ResumeWorkflowRequest(BaseModel):
    selected_columns_to_remove: list[str] = Field(default_factory=list, max_length=5000)
