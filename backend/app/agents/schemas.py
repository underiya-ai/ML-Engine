"""
Pydantic output models for every Phase 3 agent.

The LLM can only answer with these shapes, and every choice is a fixed Literal: an agent
can pick *which* allowed operation to apply, never invent a new one. Each model is
validated twice: by Pydantic (shape) and by the agent's own validate() (columns exist,
the target is never touched, the method fits the column kind).
"""

from typing import Literal

from pydantic import BaseModel, Field


ProblemType = Literal["classification", "regression", "clustering", "unknown"]

ColumnRole = Literal[
    "target",
    "identifier",
    "numerical_feature",
    "categorical_feature",
    "datetime",
    "text",
    "boolean",
    "constant",
]


# --- Data Profiler ---------------------------------------------------------

class ProfileNarrative(BaseModel):
    """What the LLM writes about the dataset (the numbers come from the saved EDA profile)."""

    summary: str = Field(description="3-5 sentences on what the data is and its overall state")
    key_findings: list[str] = Field(default_factory=list, max_length=8)


# --- Column Roles ----------------------------------------------------------

class ColumnRoleItem(BaseModel):
    column: str
    role: ColumnRole
    confidence: Literal["high", "medium", "low"] = "medium"
    reason: str = ""


class ColumnRoles(BaseModel):
    columns: list[ColumnRoleItem]
    warnings: list[str] = Field(default_factory=list)


# --- Problem Identification ------------------------------------------------

class TargetCandidate(BaseModel):
    column: str
    problem_type: ProblemType
    reason: str = ""


class ProblemIdentification(BaseModel):
    target_column: str | None = None
    problem_type: ProblemType = "unknown"
    candidates: list[TargetCandidate] = Field(default_factory=list, max_length=5)
    reason: str = ""


# --- Missing Values --------------------------------------------------------

MissingStrategy = Literal["median", "mean", "mode", "constant", "drop_rows", "keep"]


class MissingValueAction(BaseModel):
    column: str
    strategy: MissingStrategy
    value: str | None = Field(default=None, description="Only for strategy=constant")
    reason: str = ""


class MissingValuePlan(BaseModel):
    actions: list[MissingValueAction]


# --- Outliers --------------------------------------------------------------

OutlierTreatment = Literal["clip_iqr", "log1p", "keep"]


class OutlierAction(BaseModel):
    column: str
    treatment: OutlierTreatment
    reason: str = ""


class OutlierPlan(BaseModel):
    actions: list[OutlierAction]


# --- Encoding / Scaling ----------------------------------------------------

EncodingMethod = Literal["one_hot", "ordinal", "label", "frequency", "binary", "keep"]
ScalingMethod = Literal["standard", "robust", "minmax", "maxabs", "keep"]


class EncodingAction(BaseModel):
    column: str
    method: EncodingMethod
    reason: str = ""


class EncodingPlan(BaseModel):
    actions: list[EncodingAction]


class ScalingAction(BaseModel):
    column: str
    method: ScalingMethod
    reason: str = ""


class ScalingPlan(BaseModel):
    actions: list[ScalingAction]


# --- Data Cleaning (composed deterministically, never by an LLM) -----------

class CleaningStep(BaseModel):
    action: Literal[
        "drop_column", "drop_duplicates", "standardize_text",
        "fill_missing", "drop_missing_rows", "handle_outliers", "transform_skewness",
    ]
    column: str | None = None
    method: str | None = None
    value: str | None = None
    reason: str = ""
    source: str = Field(description="Which agent or decision this step comes from")


class CleaningPlan(BaseModel):
    actions: list[CleaningStep]


# --- Data Quality (rules only: wraps the saved Phase 2 report) -------------

class QualityFindingBrief(BaseModel):
    rule: str
    severity: str
    column: str | None = None
    message: str


class QualitySummary(BaseModel):
    score: int
    critical: int
    warning: int
    info: int
    findings: list[QualityFindingBrief]


# --- Review (human decision, recorded like an agent) -----------------------

class ReviewDecision(BaseModel):
    columns_to_remove: list[str]
    target_column: str | None
    problem_type: ProblemType
    target_changed_by_user: bool


# --- Phase 5: Feature Engineering ---------------------------------------------

class FeatureAction(BaseModel):
    op: Literal["date_parts", "ratio", "difference", "sum", "product"]
    columns: list[str] = Field(min_length=1, max_length=2)
    name: str | None = Field(default=None, description="New column name (not used for date_parts)")
    reason: str = ""


class FeaturePlan(BaseModel):
    actions: list[FeatureAction]


# --- Phase 5: Model Selection -------------------------------------------------

class ModelChoice(BaseModel):
    algorithm: str
    reason: str = ""


class ModelSelection(BaseModel):
    models: list[ModelChoice]
    metric: str
    reason: str = ""


# --- Phase 5: Recommendation (explains a choice; every number comes from code) --

class Recommendation(BaseModel):
    algorithm: str
    summary: str
    reasons: list[str] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)


# --- Phase 7a: Time-Series Lead Agent -------------------------------------------

class TimestampCandidate(BaseModel):
    column: str
    frequency: str
    points: int
    rows_per_timestamp: float = 1.0
    reason: str = ""


class SeriesCandidate(BaseModel):
    column: str
    values: int


class TsProfile(BaseModel):
    """Rules only: which columns can be the timeline, the value to forecast, or a series id."""
    timestamps: list[TimestampCandidate]
    targets: list[str]
    series_columns: list[SeriesCandidate] = Field(default_factory=list)
    rows: int = 0


class ForecastProblem(BaseModel):
    timestamp_column: str
    target_column: str
    horizon: int = Field(ge=1, le=365)
    reason: str = ""


class TsAnalysisSummary(BaseModel):
    """Headline facts of the time-series analysis (every number computed by statsmodels / numpy)."""
    frequency: str
    points: int
    missing_timestamps: int
    season_period: int | None
    trend: Literal["up", "down", "flat"]
    stationary: bool | None
    outliers: int
    findings: list[str] = Field(default_factory=list)


class TsCleaningPlan(BaseModel):
    fill_method: Literal["linear", "ffill", "zero"]
    outliers: Literal["keep", "smooth"]
    reason: str = ""


# --- Phase 7b: Anomaly Detection ------------------------------------------------

class LabelCandidate(BaseModel):
    column: str
    positive_value: str
    share: float
    reason: str = ""


class AnomalyProfile(BaseModel):
    """Rules only: which columns can describe a row, which could be an evaluation label."""
    features: list[str]
    excluded: dict[str, str] = Field(default_factory=dict)
    labels: list[LabelCandidate] = Field(default_factory=list)
    rows: int = 0


class AnomalyProblem(BaseModel):
    features: list[str]
    label_column: str | None = None
    positive_value: str | None = None
    expected_share: float = Field(default=0.02, ge=0.001, le=0.2)
    reason: str = ""


class AnomalyPrepPlan(BaseModel):
    numeric_missing: Literal["median", "mean"] = "median"
    categorical_encoding: Literal["auto", "onehot", "frequency"] = "auto"
    scaling: Literal["robust", "standard"] = "robust"
    log_columns: list[str] = Field(default_factory=list)
    reason: str = ""


# --- NLP (Phase 7c) ---------------------------------------------------------------------

class TextColumn(BaseModel):
    name: str
    avg_chars: float = 0
    median_words: float = 0
    missing: int = 0
    duplicates: int = 0
    duplicate_share: float = 0


class TextTargetCandidate(BaseModel):
    column: str
    kind: Literal["classification", "regression"]
    classes: int | None = None
    reason: str = ""


class NlpProfile(BaseModel):
    """Rules only: the text columns, possible targets, extra columns and a language guess."""
    text_columns: list[TextColumn]
    targets: list[TextTargetCandidate] = Field(default_factory=list)
    extra_columns: list[str] = Field(default_factory=list)
    excluded: dict[str, str] = Field(default_factory=dict)
    language: str = "en"
    rows: int = 0


class NlpProblem(BaseModel):
    task: Literal["classification", "regression", "topics", "llm_labeling"]
    text_columns: list[str]
    target_column: str | None = None
    class_names: list[str] = Field(default_factory=list)
    extra_features: list[str] = Field(default_factory=list)
    embed_model: Literal["minilm_en", "minilm_multi"] = "minilm_en"
    reason: str = ""


class NlpPrepPlan(BaseModel):
    strip_html: bool = True
    mask_urls: bool = True
    mask_emails: bool = True
    mask_phones: bool = True
    mask_names: bool = True
    drop_duplicates: bool = True
    min_chars: int = Field(default=3, ge=0, le=200)
    reason: str = ""


class LabelSuggestion(BaseModel):
    row: int
    label: str


class LabelSuggestions(BaseModel):
    labels: list[LabelSuggestion] = Field(default_factory=list)
    reason: str = ""


class TopicName(BaseModel):
    topic: int
    name: str = Field(max_length=60)


class TopicNames(BaseModel):
    names: list[TopicName] = Field(default_factory=list)
    summaries: dict[str, str] = Field(default_factory=dict)  # topic id -> AI summary (only with data sharing)


# --- Graph (Phase 7d) -------------------------------------------------------------------

class EdgePair(BaseModel):
    source: str
    target: str
    overlap: float = 0
    named: bool = True


class GraphLabelCandidate(BaseModel):
    column: str
    kind: Literal["classification", "regression"]
    classes: int | None = None
    labelled_share: float = 0
    named: bool = False
    reason: str = ""


class NodeTableCandidate(BaseModel):
    dataset_id: str
    name: str
    version: int
    id_column: str
    overlap: float
    matched: int = 0
    table_share: float = 0.0
    feature_columns: dict[str, str] = Field(default_factory=dict)   # column -> numeric | categorical
    excluded: dict[str, str] = Field(default_factory=dict)
    labels: list[GraphLabelCandidate] = Field(default_factory=list)


class GraphProfile(BaseModel):
    """Rules only: edge columns, weights, timestamps, graph shape and candidate node tables."""
    edge_pairs: list[EdgePair]
    weight_options: list[str] = Field(default_factory=list)
    time_options: list[str] = Field(default_factory=list)
    directed_guess: bool = False
    reciprocity: float = 0
    nodes: int = 0
    edges: int = 0
    node_tables: list[NodeTableCandidate] = Field(default_factory=list)


class NodeTableChoice(BaseModel):
    dataset_id: str
    version: int | None = None
    id_column: str


class GraphProblem(BaseModel):
    task: Literal["node_prediction", "link_prediction", "insights"]
    source: str
    target: str
    weight: str | None = None
    time: str | None = None
    directed: bool = False
    node_table: NodeTableChoice | None = None
    label_column: str | None = None
    node_features: list[str] = Field(default_factory=list)
    reason: str = ""


class GraphPrepPlan(BaseModel):
    remove_self_loops: bool = True
    merge_duplicates: bool = True
    weight_rule: Literal["sum", "max", "count"] = "sum"
    keep_isolated: bool = True
    largest_component_only: bool = False
    reason: str = ""


class CommunityName(BaseModel):
    community: int
    name: str = Field(max_length=60)


class CommunityNames(BaseModel):
    names: list[CommunityName] = Field(default_factory=list)


# --- Phase 7e: Vision (images) ------------------------------------------------------------

class VisionProfile(BaseModel):
    """Rules only: what the image dataset holds (counts, classes, broken files, duplicates)."""
    images: int
    usable: int
    broken: int = 0
    labelled: int = 0
    unlabelled: int = 0
    classes: dict[str, int] = Field(default_factory=dict)
    exact_duplicates: int = 0
    conflicting_duplicates: int = 0
    small_images: int = 0


class VisionProblem(BaseModel):
    task: Literal["classification", "explore"]
    classes: list[str] = Field(default_factory=list)
    backbones: list[str] = Field(default_factory=list)
    drop_duplicates: bool = True
    reason: str = ""
