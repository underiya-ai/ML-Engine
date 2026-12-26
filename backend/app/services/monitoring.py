"""
Model monitoring (Phase 9): has the data sent to a model drifted away from its training data?

Reference = the dataset version the model was trained on (its input columns only).
Current   = another dataset version of the same workspace, or the rows sent to the model
            (kept only when the workspace allows it: log_prediction_inputs, admins only).

The tests follow Evidently's defaults (without the library: it would downgrade plotly and
bring telemetry and ~20 packages):
- numbers:    reference <= 1000 rows: two-sample KS test, drift if p < 0.05;
              more rows: Wasserstein distance divided by the reference std, drift if > 0.1
- categories: reference <= 1000 rows: chi-square test, drift if p < 0.05;
              more rows: Jensen-Shannon distance, drift if > 0.1
- PSI is shown next to each column (0.1-0.25 moderate, > 0.25 large); it does not decide.
- the dataset has drifted when at least half of the compared columns drifted.
"""

import uuid

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import BadRequest, NotFound
from app.core.json_utils import to_jsonable
from app.models import Dataset, DatasetVersion, ModelVersion, PredictionSample, RegisteredModel, Workspace
from app.repositories.tenant import TenantContext
from app.services import versions


SMALL_REFERENCE = 1000
P_VALUE = 0.05
DISTANCE = 0.1
DATASET_SHARE = 0.5
MAX_ROWS = 200_000          # bigger tables are sampled (fixed seed) before testing
MIN_CURRENT_ROWS = 30
MAX_CATEGORIES = 50         # a text column with more distinct values is free text: not compared
EPS = 1e-6


# ---- keeping prediction inputs -------------------------------------------------------------------

def keep_samples(db: Session, workspace_id: uuid.UUID, model: RegisteredModel, frame: pd.DataFrame) -> int:
    """Store the newest rows sent to this model when the workspace allows it. Returns rows kept."""
    workspace = db.get(Workspace, workspace_id)
    if workspace is None or not workspace.log_prediction_inputs or frame.empty:
        return 0
    limit = get_settings().prediction_sample_rows
    rows = to_jsonable(frame.head(limit).to_dict(orient="records"))
    db.add_all(PredictionSample(organization_id=model.organization_id, model_id=model.id, record=row) for row in rows)
    db.flush()
    # Keep only the newest `limit` rows of this model
    cutoff = db.scalar(select(PredictionSample.created_at).where(PredictionSample.model_id == model.id)
                       .order_by(PredictionSample.created_at.desc(), PredictionSample.id.desc())
                       .offset(limit).limit(1))
    if cutoff is not None:
        db.execute(delete(PredictionSample).where(PredictionSample.model_id == model.id,
                                                  PredictionSample.created_at <= cutoff))
    return len(rows)


def sample_count(db: Session, model_id: uuid.UUID) -> int:
    return db.scalar(select(func.count()).select_from(PredictionSample).where(PredictionSample.model_id == model_id))


# ---- statistics ----------------------------------------------------------------------------------

def _psi(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    ref_share = np.clip(ref_share, EPS, None)
    cur_share = np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def numeric_drift(ref: pd.Series, cur: pd.Series) -> dict:
    ref = pd.to_numeric(ref, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(cur, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) < 2 or len(cur) < 2:
        return {"test": "none", "drift": False, "note": "too few values"}
    if len(ref) <= SMALL_REFERENCE:
        p = float(stats.ks_2samp(ref, cur).pvalue)
        test, score, threshold, drift = "KS test (p-value)", p, P_VALUE, p < P_VALUE
    else:
        spread = float(np.std(ref)) or 1.0
        score = float(stats.wasserstein_distance(ref, cur) / spread)
        test, threshold, drift = "Wasserstein distance (normed)", DISTANCE, score > DISTANCE
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(edges) < 2:
        psi = 0.0
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        psi = _psi(np.histogram(ref, edges)[0] / len(ref), np.histogram(cur, edges)[0] / len(cur))
    return {"test": test, "score": round(score, 6), "threshold": threshold, "drift": bool(drift),
            "psi": round(psi, 4),
            "reference": {"mean": float(np.mean(ref)), "std": float(np.std(ref)), "median": float(np.median(ref))},
            "current": {"mean": float(np.mean(cur)), "std": float(np.std(cur)), "median": float(np.median(cur))},
            "histogram": _histogram(ref, cur)}


def _histogram(ref: np.ndarray, cur: np.ndarray, bins: int = 20) -> dict:
    low, high = float(min(ref.min(), cur.min())), float(max(ref.max(), cur.max()))
    if low == high:
        high = low + 1.0
    edges = np.linspace(low, high, bins + 1)
    return {"edges": [round(e, 6) for e in edges.tolist()],
            "reference": (np.histogram(ref, edges)[0] / len(ref)).round(5).tolist(),
            "current": (np.histogram(cur, edges)[0] / len(cur)).round(5).tolist()}


def categorical_drift(ref: pd.Series, cur: pd.Series) -> dict:
    ref = ref.dropna().astype(str)
    cur = cur.dropna().astype(str)
    if len(ref) < 2 or len(cur) < 2:
        return {"test": "none", "drift": False, "note": "too few values"}
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    ref_share, cur_share = ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum()
    if len(ref) <= SMALL_REFERENCE:
        if len(categories) < 2:
            p = 1.0
        else:  # current counts against what the reference shares expect (a new category counts strongly)
            expected = np.clip(ref_share, EPS, None)
            expected = expected / expected.sum() * cur_counts.sum()
            p = float(stats.chisquare(cur_counts, expected).pvalue)
        test, score, threshold, drift = "Chi-square test (p-value)", p, P_VALUE, p < P_VALUE
    else:
        score = float(jensenshannon(ref_share, cur_share, base=2))
        test, threshold, drift = "Jensen-Shannon distance", DISTANCE, score > DISTANCE
    top = np.argsort(-(ref_share + cur_share))[:15]
    return {"test": test, "score": round(score, 6), "threshold": threshold, "drift": bool(drift),
            "psi": round(_psi(ref_share, cur_share), 4),
            "new_categories": sorted(set(cur.unique()) - set(ref.unique()))[:20],
            "categories": [{"value": categories[i], "reference": round(float(ref_share[i]), 5),
                            "current": round(float(cur_share[i]), 5)} for i in top]}


def _column_kind(entry: dict, ref: pd.Series) -> str:
    kind = entry.get("kind")
    if kind in ("image", "datetime"):
        return "skip"
    if kind == "number" or (kind == "any" and pd.api.types.is_numeric_dtype(ref)):
        return "number"
    distinct = ref.dropna().astype(str).nunique()
    return "category" if distinct <= MAX_CATEGORIES else "skip"


def compare(reference: pd.DataFrame, current: pd.DataFrame, schema: list[dict]) -> dict:
    if len(current) < MIN_CURRENT_ROWS:
        raise BadRequest(f"The current data has {len(current)} rows; at least {MIN_CURRENT_ROWS} are needed",
                         code="too_few_rows")
    reference = reference.sample(MAX_ROWS, random_state=0) if len(reference) > MAX_ROWS else reference
    current = current.sample(MAX_ROWS, random_state=0) if len(current) > MAX_ROWS else current
    columns, skipped = [], []
    for entry in schema:
        name = entry["name"]
        if name not in reference.columns:
            continue
        if name not in current.columns:
            skipped.append({"column": name, "reason": "missing from the current data"})
            continue
        kind = _column_kind(entry, reference[name])
        if kind == "skip":
            skipped.append({"column": name, "reason": f"{entry.get('kind')} column (not compared)"})
            continue
        result = (numeric_drift if kind == "number" else categorical_drift)(reference[name], current[name])
        result.update(column=name, kind=kind,
                      missing_reference=round(float(reference[name].isna().mean()), 4),
                      missing_current=round(float(current[name].isna().mean()), 4))
        columns.append(result)
    tested = [c for c in columns if c["test"] != "none"]
    drifted = [c for c in tested if c["drift"]]
    share = len(drifted) / len(tested) if tested else 0.0
    columns.sort(key=lambda c: (not c["drift"], -(c.get("psi") or 0)))
    return {"dataset_drift": bool(tested) and share >= DATASET_SHARE, "drifted_columns": len(drifted),
            "compared_columns": len(tested), "drift_share": round(share, 4), "share_threshold": DATASET_SHARE,
            "reference_rows": int(len(reference)), "current_rows": int(len(current)),
            "columns": columns, "skipped": skipped,
            "method": "Evidently defaults: KS / chi-square up to 1000 reference rows, otherwise Wasserstein / "
                      "Jensen-Shannon (0.1); dataset drift when at least half of the columns drifted"}


# ---- report --------------------------------------------------------------------------------------

def _model_version(db: Session, ctx: TenantContext, model_id: uuid.UUID, number: int | None):
    model = db.scalar(select(RegisteredModel).where(RegisteredModel.id == model_id,
                                                    RegisteredModel.organization_id == ctx.organization_id,
                                                    RegisteredModel.workspace_id == ctx.workspace_id))
    if model is None:
        raise NotFound("Model")
    stmt = select(ModelVersion).where(ModelVersion.model_id == model.id)
    stmt = stmt.where(ModelVersion.version == number) if number else stmt.where(ModelVersion.stage == "production")
    version = db.scalar(stmt.order_by(ModelVersion.version.desc()).limit(1))
    if version is None:
        raise NotFound("Model version" if number else "Production version")
    return model, version


def _workspace_version(db: Session, ctx: TenantContext, version_id: uuid.UUID) -> DatasetVersion:
    version = db.get(DatasetVersion, version_id)
    dataset = db.get(Dataset, version.dataset_id) if version else None
    if version is None or dataset is None or dataset.organization_id != ctx.organization_id \
            or dataset.workspace_id != ctx.workspace_id:
        raise NotFound("Dataset version")
    return version


def drift_report(db: Session, ctx: TenantContext, model_id: uuid.UUID, *, version: int | None = None,
                 dataset_id: uuid.UUID | None = None, dataset_version: int | None = None,
                 use_samples: bool = False) -> dict:
    model, mv = _model_version(db, ctx, model_id, version)
    schema = mv.signature.get("input_schema") or []
    if model.problem_type == "forecasting" or model.problem_type.startswith("graph_") or not schema:
        raise BadRequest("Drift reports need a model that takes table rows", code="drift_not_supported")
    ref_id = (mv.training_info or {}).get("dataset_version_id")
    if not ref_id:
        raise BadRequest("This model version does not record its training data", code="no_reference")
    try:
        reference = versions.read(_workspace_version(db, ctx, uuid.UUID(ref_id)))
    except (FileNotFoundError, NotFound):
        raise BadRequest("The training data of this model is no longer available", code="no_reference")

    if use_samples:
        rows = db.scalars(select(PredictionSample.record).where(PredictionSample.model_id == model.id)
                          .order_by(PredictionSample.created_at.desc())).all()
        current = pd.DataFrame(list(rows))
        source = {"kind": "predictions", "rows": len(current)}
    else:
        if dataset_id is None:
            raise BadRequest("Choose a dataset to compare, or the rows sent to the model")
        dataset = db.scalar(select(Dataset).where(Dataset.id == dataset_id,
                                                  Dataset.organization_id == ctx.organization_id,
                                                  Dataset.workspace_id == ctx.workspace_id))
        if dataset is None:
            raise NotFound("Dataset")
        number = dataset_version or dataset.latest_version
        dv = db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id,
                                                    DatasetVersion.version == number))
        if dv is None:
            raise NotFound("Dataset version")
        current = versions.read(dv)
        source = {"kind": "dataset", "dataset_id": str(dataset.id), "name": dataset.name, "version": number}

    report = compare(reference, current, schema)
    return {"model_id": str(model.id), "model": model.name, "version": mv.version, "current": source,
            "reference": {"dataset_version_id": ref_id}, **report}
