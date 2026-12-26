# Import every model here so Alembic autogenerate can see them
from app.models.account_token import TOKEN_PURPOSES, AccountToken
from app.models.agent_run import AgentRun
from app.models.approval import APPROVAL_KINDS, APPROVAL_STATUSES, ApprovalRequest
from app.models.audit import AuditLog
from app.models.compute import COMPUTE_PROVIDERS, ComputeConnection
from app.models.auth import RefreshToken
from app.models.job import EVENT_LEVELS, JOB_KINDS, JOB_QUEUES, JOB_STATUSES, Job, WorkerHeartbeat, WorkflowEvent
from app.models.model_candidate import CANDIDATE_STATUSES, ModelCandidate
from app.models.notification import NOTIFICATION_KINDS, Notification
from app.models.dataset import PROFILE_KINDS, Dataset, DatasetProfile, DatasetVersion
from app.models.organization import ROLES, Organization, OrganizationMember, Project, Workspace
from app.models.runner import RUNNER_TASK_STATUSES, ComputeRunner, RunnerTask
from app.models.registry import MODEL_STAGES, PREDICTION_SOURCES, ApiKey, ModelVersion, PredictionRequest, PredictionSample, RegisteredModel
from app.models.user import APPROVAL_STATUSES, User
from app.models.workflow import MODALITIES, WORKFLOW_STATUSES, WORKFLOW_TYPES, Workflow

__all__ = [
    "AgentRun", "ComputeConnection", "COMPUTE_PROVIDERS", "APPROVAL_KINDS", "APPROVAL_STATUSES", "ApprovalRequest", "AuditLog", "Dataset", "DatasetProfile", "DatasetVersion", "PROFILE_KINDS", "Organization", "OrganizationMember", "Project", "RefreshToken",
    "ROLES", "User", "Job", "JOB_KINDS", "JOB_STATUSES", "EVENT_LEVELS", "WorkflowEvent", "ModelCandidate",
    "CANDIDATE_STATUSES", "Notification", "NOTIFICATION_KINDS", "MODALITIES", "WORKFLOW_STATUSES", "WORKFLOW_TYPES", "Workflow", "Workspace",
    "RegisteredModel", "ModelVersion", "ApiKey", "PredictionRequest", "MODEL_STAGES", "PREDICTION_SOURCES",
    "AccountToken", "TOKEN_PURPOSES", "WorkerHeartbeat", "JOB_QUEUES", "PredictionSample", "APPROVAL_STATUSES",
    "ComputeRunner", "RunnerTask", "RUNNER_TASK_STATUSES",
]
