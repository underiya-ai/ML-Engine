"""
Saved profiles: EDA, Data Quality, AI Insights and the YData report, per dataset VERSION.

- Versions are immutable, so a result is computed once and saved in the DB; later requests
  (also after a server restart) get the same result.
- For now the computation runs inside the request (the background queue comes in Phase 8).
  If two requests ask for the first time together, only one computes: it "claims" the row
  (unique constraint + conditional UPDATE) and the other gets 409 profile_in_progress.
- If the process dies mid-way, a "running" row can get stuck: a running row older than
  15 minutes is treated as stale and computed again.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.core.errors import BadRequest, Conflict
from app.models import Dataset, DatasetProfile, DatasetVersion
from app.repositories.tenant import TenantContext
from app.services import eda as eda_service
from app.services import quality as quality_service
from app.services import versions
from app.services.storage import dataset_prefix, get_storage


logger = logging.getLogger(__name__)

STALE_RUNNING_AFTER = timedelta(minutes=15)
UNIQUE_CONSTRAINT = "uq_dataset_profiles_version_kind_target_analyzer"


@dataclass(frozen=True)
class Analyzer:
    version: int            # bump when the code changes -> old results become stale automatically
    uses_target: bool
    compute: Callable[[Dataset, DatasetVersion, str | None], tuple[dict | None, str | None]]


def _eda(dataset: Dataset, version: DatasetVersion, target: str | None):
    result = eda_service.run_eda_df(versions.read(version), f"{dataset.name} (v{version.version})", target)
    return result, None


def _quality(dataset: Dataset, version: DatasetVersion, target: str | None):
    return quality_service.run_quality(versions.read(version), target), None


def _insights(dataset: Dataset, version: DatasetVersion, target: str | None):
    from app.agents.summary_agent import summary_agent
    from app.services.profile_extractor import extract_profile_data

    from app.services import data_kind

    profile = extract_profile_data(str(versions.path_of(version)), version.encoding)
    profile["dataset_name"] = dataset.name            # not the stored file name (original.csv)
    kind = data_kind.describe(versions.read(version))
    summary = summary_agent({"profile_state": profile, "dataset_name": f"{dataset.name} (v{version.version})",
                             "data_kind": {k: v for k, v in kind.items() if k != "column_kinds"}})["summary_state"]
    return {"profile": profile, "summary": summary, "data_kind": kind}, None


def _report(dataset: Dataset, version: DatasetVersion, target: str | None):
    from app.services.profile_report import generate_profile_report

    key = f"{dataset_prefix(dataset.organization_id, dataset.workspace_id, dataset.id)}/reports/v{version.version}/profile_report.html"
    generate_profile_report(str(versions.path_of(version)), get_storage().path(key),
                            title=f"{dataset.name} (v{version.version})", encoding=version.encoding)
    return None, key


ANALYZERS: dict[str, Analyzer] = {
    "eda": Analyzer(version=1, uses_target=True, compute=_eda),
    "quality": Analyzer(version=quality_service.ANALYZER_VERSION, uses_target=True, compute=_quality),
    "insights": Analyzer(version=2, uses_target=False, compute=_insights),   # 2: fits the kind of data
    "report": Analyzer(version=1, uses_target=False, compute=_report),
}


def _find(db: Session, version: DatasetVersion, kind: str, target: str, analyzer_version: int):
    return db.scalar(select(DatasetProfile).where(
        DatasetProfile.dataset_version_id == version.id,
        DatasetProfile.kind == kind,
        DatasetProfile.target_column == target,
        DatasetProfile.analyzer_version == analyzer_version,
    ))


def _claim(db: Session, version: DatasetVersion, kind: str, target: str, analyzer_version: int,
           existing: DatasetProfile | None, refresh: bool) -> uuid.UUID | None:
    """Claim the row by setting it to 'running'. Returns None if someone else is running it."""

    if existing is None:
        return db.scalar(
            pg_insert(DatasetProfile)
            .values(id=uuid.uuid4(), organization_id=version.organization_id, dataset_version_id=version.id,
                    kind=kind, target_column=target, analyzer_version=analyzer_version, status="running")
            .on_conflict_do_nothing(constraint=UNIQUE_CONSTRAINT)
            .returning(DatasetProfile.id)
        )

    stale_before = datetime.now(timezone.utc) - STALE_RUNNING_AFTER
    claimable = [
        DatasetProfile.status == "failed",
        and_(DatasetProfile.status == "running", DatasetProfile.updated_at < stale_before),
    ]
    if refresh:
        claimable.append(DatasetProfile.status == "completed")

    return db.scalar(
        update(DatasetProfile)
        .where(DatasetProfile.id == existing.id, or_(*claimable))
        .values(status="running", error=None, updated_at=func.now())
        .returning(DatasetProfile.id)
        .execution_options(synchronize_session=False)
    )


def _record_shape(db: Session, dataset: Dataset, version: DatasetVersion, result: dict | None) -> None:
    """EDA/quality counted the exact rows: store them on the version (and the dataset for v1)."""
    rows = (result or {}).get("overview", {}).get("rows", (result or {}).get("rows"))
    if rows is None or version.rows == rows:
        return
    version.rows = rows
    if version.version == 1:
        dataset.rows = rows
        dataset.columns = version.columns


def get_or_compute(
    db: Session,
    ctx: TenantContext,
    dataset: Dataset,
    version: DatasetVersion,
    kind: str,
    target: str | None = None,
    refresh: bool = False,
) -> DatasetProfile:

    analyzer = ANALYZERS[kind]
    target = (target or "").strip() if analyzer.uses_target else ""

    if target and target not in versions.column_names(version):
        raise BadRequest(f"Target column '{target}' not found in version {version.version}", code="unknown_target")
    db.commit()  # persist anything ensure_schema filled in

    existing = _find(db, version, kind, target, analyzer.version)
    if existing is not None and existing.status == "completed" and not refresh:
        return existing

    profile_id = _claim(db, version, kind, target, analyzer.version, existing, refresh)
    db.commit()

    if profile_id is None:
        latest = _find(db, version, kind, target, analyzer.version)
        db.refresh(latest)
        if latest.status == "completed" and not refresh:
            return latest  # someone else finished computing in the meantime
        raise Conflict("This analysis is already being computed; try again in a few seconds",
                       code="profile_in_progress")

    logger.info("Computing %s profile for dataset %s v%s (target=%r)", kind, dataset.id, version.version, target)
    try:
        result, artifact_key = analyzer.compute(dataset, version, target or None)
    except Exception as e:
        db.rollback()
        db.execute(update(DatasetProfile).where(DatasetProfile.id == profile_id)
                   .values(status="failed", error=str(e)[:4000]))
        db.commit()
        if isinstance(e, ValueError):
            raise BadRequest(str(e)) from e
        raise

    # Explicit UPDATE: the session does not expire objects on commit, so an attribute
    # assignment on a stale in-memory copy could be skipped as "unchanged".
    db.execute(
        update(DatasetProfile)
        .where(DatasetProfile.id == profile_id)
        .values(status="completed", result=result, artifact_key=artifact_key, error=None,
                computed_at=datetime.now(timezone.utc))
        .execution_options(synchronize_session=False)
    )
    _record_shape(db, dataset, version, result)
    db.commit()
    profile = db.get(DatasetProfile, profile_id)
    db.refresh(profile)
    return profile


def to_out(profile: DatasetProfile, version: DatasetVersion) -> dict:
    return {
        "id": profile.id,
        "dataset_id": version.dataset_id,
        "version": version.version,
        "kind": profile.kind,
        "target": profile.target_column or None,
        "status": profile.status,
        "analyzer_version": profile.analyzer_version,
        "computed_at": profile.computed_at,
        "error": profile.error,
        "result": profile.result,
    }


def artifact_path(db: Session, profile_id: uuid.UUID):
    profile = db.get(DatasetProfile, profile_id)
    return get_storage().path(profile.artifact_key)
