"""
Typed state of the Phase 3 orchestrator graph (shared by the Tabular Lead Agent subgraph).

Only small, JSON-safe values live here: ids, paths and validated agent outputs as dicts.
Large data (EDA / quality profiles, the files themselves) stays in Postgres and storage,
because the checkpointer saves the whole state after every step.
"""

from typing import Annotated

from pydantic import BaseModel, Field


def merge(left: dict | None, right: dict | None) -> dict:
    """Reducer: parallel agents each add their own key instead of overwriting the dict."""
    return {**(left or {}), **(right or {})}


class WorkflowState(BaseModel):
    workflow_id: str
    organization_id: str
    dataset_id: str
    version_id: str
    file_path: str
    file_encoding: str | None = None
    output_dir: str

    # Target: given at start (user), proposed by problem identification (agent), or set at review
    target_column: str | None = None
    target_source: str | None = None
    modality_override: str | None = None

    routing: dict | None = None
    agents: Annotated[dict[str, dict], merge] = Field(default_factory=dict)
    review: dict | None = None
    approved: Annotated[dict[str, dict], merge] = Field(default_factory=dict)  # gate kind -> applied plan
    cancelled: dict | None = None  # set when the user rejects at a gate
    artifacts: Annotated[dict[str, dict], merge] = Field(default_factory=dict)  # stage -> {"path", "report"}
    # Phase 5: what training produced (leaderboard summary) and what evaluation found
    training: dict | None = None
    evaluation: dict | None = None
    report: dict | None = None
