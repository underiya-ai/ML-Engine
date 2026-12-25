"""
Vision approval gates. Same contract as the other gates: approve, approve with edits, or reject;
an edit passes the same rules as an agent's plan.

    vision_review         task, classes to keep, backbones, drop duplicates
    vision_prepare_plan   augmented copies, shrinking large images, which images are the hidden
                          test (the platform's own split or the dataset's test folder; Phase 7e3)
    vision_training_plan  models, metric, time budget, hyperparameters (Phase 7H), and where the
                          fine-tuned models run (Kaggle GPU only, with consent; Phase 7e2)
    vision_clusters       number of groups, their names, share of odd images (explore only)
"""

from app.agents import remote_plan
from app.agents.tabular import training_support as support
from app.agents.tabular.context import output
from app.agents.vision import context, problem as vision_problem
from app.ml import hyperparams as HP
from app.core.config import get_settings
from app.ml.vision import explore as X, models as vision_models, pretrained
from app.services.remote_gpu import access as remote_access


GATE_NODES = {
    "vision_review": "approve_vision_review",
    "vision_prepare_plan": "approve_vision_prepare",
    "vision_training_plan": "approve_vision_training",
    "vision_clusters": "approve_vision_clusters",
}
PLAN_AGENT = {"vision_review": "vision_problem", "vision_prepare_plan": "vision_profiler",
              "vision_training_plan": "vision_model_selection",
              "vision_clusters": "vision_explore"}
TASKS = ("classification", "explore")
MAX_NAME = 60


def _evidence(state, agent: str) -> dict:
    return (state.agents.get(agent) or {}).get("evidence") or {}


def _number(value, low, high) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


# --- review ----------------------------------------------------------------------------

def review_payload(state) -> dict:
    evidence = _evidence(state, "vision_profiler")
    classes = [{"name": c, "images": n, "enough": n >= context.MIN_PER_CLASS,
                "examples": evidence.get("examples", {}).get(c, [])} for c, n in evidence.get("classes", {}).items()]
    enough = sum(1 for c in classes if c["enough"])
    tasks = [{"task": "classification", "disabled": enough < 2,
              "reason": None if enough >= 2 else f"needs two class folders with {context.MIN_PER_CLASS}+ images each"},
             {"task": "explore", "disabled": False, "reason": None}]
    backbones = [{"key": b.key, "label": b.label, "size_mb": b.size_mb, "license": b.license, "dim": b.dim,
                  "installed": pretrained.available(b.key)} for b in pretrained.BACKBONES.values()]
    return {"message": "Confirm what to do with the images", "tasks": tasks, "classes": classes,
            "backbones": backbones, "facts": {k: evidence.get(k) for k in (
                "images", "usable", "broken", "labelled", "unlabelled", "exact_duplicates", "conflicting_duplicates",
                "small_images", "median_size", "formats")},
            "broken_examples": evidence.get("broken_examples", []),
            "unlabelled_examples": evidence.get("examples", {}).get("(no label)", []),
            "min_per_class": context.MIN_PER_CLASS, "source": context.image_source(state),
            "agent_reason": output(state, "vision_problem").get("reason")}


def validate_review(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("task", "classes", "backbones", "drop_duplicates")
    plan = {**vision_problem.proposed(state), **{k: v for k, v in (edits or {}).items() if k in keys and v is not None}}
    counts = _evidence(state, "vision_profiler").get("classes", {})
    errors = []
    if plan["task"] not in TASKS:
        errors.append({"column": "task", "reason": f"task must be one of {list(TASKS)}"})
    classes = list(dict.fromkeys(str(c) for c in plan.get("classes") or []))
    if plan["task"] == "classification":
        for name in classes:
            if name not in counts:
                errors.append({"column": name, "reason": f"'{name}' is not a class folder of this dataset"})
            elif counts[name] < context.MIN_PER_CLASS:
                errors.append({"column": name, "reason": f"'{name}' has {counts[name]} images; at least "
                                                         f"{context.MIN_PER_CLASS} are needed"})
        if len(classes) < 2:
            errors.append({"column": "classes", "reason": "choose at least two classes"})
        if plan["drop_duplicates"] is not True:
            errors.append({"column": "drop_duplicates",
                           "reason": "copies of one picture in train and test would inflate the score"})
    else:
        classes = []
    backbones = list(dict.fromkeys(plan.get("backbones") or []))
    if not backbones:
        errors.append({"column": "backbones", "reason": "choose at least one pretrained model"})
    for key in backbones:
        if key not in pretrained.BACKBONES:
            errors.append({"column": key, "reason": f"choose from {list(pretrained.BACKBONES)}"})
        elif not pretrained.available(key):
            errors.append({"column": key, "reason": pretrained.missing_reason(key)})
    if not isinstance(plan["drop_duplicates"], bool):
        errors.append({"column": "drop_duplicates", "reason": "must be true or false"})
    plan.update(classes=classes, backbones=backbones)
    return plan, errors


# --- preparation (Phase 7e3) ------------------------------------------------------------

MAX_SIDES = (256, 4096)
TEST_SPLITS = ("own", "dataset")


def _prepare_counts(state) -> dict:
    """Per class: images in the dataset's test split, and the others (augmented ones counted apart)."""
    review = context.choice(state)
    frame = context.load_manifest(state)
    frame = frame[~frame["broken"].fillna(False).astype(bool)]
    if review["task"] == "classification":
        frame = frame[frame["label"].astype("string").isin(review["classes"])]
    test = frame["split"].astype("string") == "test"
    out = {"test": int(test.sum()), "augmented_in_test": int((test & frame["augmented"]).sum()), "classes": {}}
    for name in review.get("classes") or []:
        mine = frame["label"].astype("string") == name
        out["classes"][name] = {"test": int((mine & test).sum()), "train": int((mine & ~test & ~frame["augmented"]).sum()),
                                "train_augmented": int((mine & ~test & frame["augmented"]).sum())}
    return out


def _dataset_test_reason(state, counts: dict) -> str | None:
    """Why the dataset's own test folder cannot be the hidden test (None = it can)."""
    if context.choice(state)["task"] != "classification":
        return "only for classification"
    if not counts["test"]:
        return "the upload has no test folder or test split"
    for name, c in counts["classes"].items():
        if not c["test"]:
            return f"class '{name}' has no image in the dataset's test split"
        if c["train"] + c["train_augmented"] < context.MIN_PER_CLASS:
            return f"class '{name}' has fewer than {context.MIN_PER_CLASS} images outside the test split"
    return None


def proposed_prepare(state) -> dict:
    evidence = _evidence(state, "vision_profiler")
    return {"drop_augmented": bool(evidence.get("augmented")),
            "max_side": context.LARGE_SIDE if evidence.get("large_images") else None, "test_split": "own"}


def prepare_payload(state) -> dict:
    evidence = _evidence(state, "vision_profiler")
    counts = _prepare_counts(state)
    reason = _dataset_test_reason(state, counts)
    return {"message": "Check how the images are prepared before the models see them",
            "facts": {k: evidence.get(k) for k in ("images", "usable", "augmented", "splits", "large_images",
                                                   "large_mb", "largest_side", "median_size")},
            "augmented_examples": evidence.get("augmented_examples", []), "counts": counts,
            "test_options": [{"value": "own", "disabled": False, "reason": None},
                             {"value": "dataset", "disabled": reason is not None, "reason": reason}],
            "max_side_range": list(MAX_SIDES), "large_side": context.LARGE_SIDE,
            "source": context.image_source(state),
            "agent_reason": "Rules: augmented copies are dropped so no copy sits on both sides of the split; "
                            "images over 1,024 px are shrunk (the models look at 224 px); the platform makes "
                            "its own hidden test split by duplicate group."}


def validate_prepare(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("drop_augmented", "max_side", "test_split")
    plan = {**proposed_prepare(state), **{k: v for k, v in (edits or {}).items() if k in keys}}
    errors = []
    if not isinstance(plan["drop_augmented"], bool):
        errors.append({"column": "drop_augmented", "reason": "must be true or false"})
    side = plan["max_side"]
    if side is not None and not (isinstance(side, int) and not isinstance(side, bool)
                                 and MAX_SIDES[0] <= side <= MAX_SIDES[1]):
        errors.append({"column": "max_side", "reason": f"must be empty (keep sizes) or {MAX_SIDES[0]}-{MAX_SIDES[1]} px"})
    if plan["test_split"] not in TEST_SPLITS:
        errors.append({"column": "test_split", "reason": f"must be one of {list(TEST_SPLITS)}"})
        return plan, errors
    counts = _prepare_counts(state)
    if plan["test_split"] == "dataset":
        reason = _dataset_test_reason(state, counts)
        if reason:
            errors.append({"column": "test_split", "reason": f"the dataset's test split cannot be used: {reason}"})
    augmented = _evidence(state, "vision_profiler").get("augmented") or 0
    if plan["drop_augmented"] is False and augmented:
        if plan["test_split"] != "dataset":
            errors.append({"column": "drop_augmented", "reason": "augmented copies would sit on both sides of the "
                                                                "platform's split and inflate the score; drop them "
                                                                "or use the dataset's own test split"})
        elif counts["augmented_in_test"]:
            errors.append({"column": "drop_augmented", "reason": f"{counts['augmented_in_test']} augmented image(s) "
                                                                "are in the dataset's test split; drop them"})
    return plan, errors


# --- training --------------------------------------------------------------------------

def _selection(state) -> tuple[dict, dict]:
    return output(state, "vision_model_selection"), _evidence(state, "vision_model_selection")


def proposed_training(state) -> dict:
    out, evidence = _selection(state)
    return {"models": [m["algorithm"] for m in out.get("models", [])],
            "metric": out.get("metric") or evidence.get("default_metric"),
            "budget_minutes": support.DEFAULT_BUDGET_MINUTES, "hyperparams": {}, "where": {},
            "remote_consent": False}


REMOTE_NOTE = ("Runs on your own Kaggle account (free GPU quota, about 30 hours a week). Only the training images "
               "are uploaded, shrunk to 256 px and saved again as JPEG (no file names, no class names, no photo "
               "details); the hidden test images never leave this server and every score is computed here.")


def _capable(shortlist: dict, key: str) -> bool:
    return vision_models.is_finetuned(key) and not (shortlist.get(key) or {}).get("unavailable")


def _remote_payload(state, evidence: dict) -> dict:
    tuned = [s for s in evidence.get("shortlist", []) if s.get("remote_only") and not s["unavailable"]]
    return remote_plan.payload([s["algorithm"] for s in tuned],
                               [s["algorithm"] for s in tuned if not s["excluded_reason"]],
                               REMOTE_NOTE, remote_access.workspace_allows(state))


def training_payload(state) -> dict:
    out, evidence = _selection(state)
    chosen = {m["algorithm"]: m.get("reason") for m in out.get("models", [])}
    options = []
    for item in evidence.get("shortlist", []):
        warning = item["unavailable"] or (f"{item['excluded_reason']}; you can still choose it"
                                          if item["excluded_reason"] else None)
        if item.get("remote_only") and not warning:
            warning = "runs only on a Kaggle GPU (choose it under Run on)"
        options.append({**item, "selected": item["algorithm"] in chosen, "agent_reason": chosen.get(item["algorithm"]),
                        "warning": warning, "disabled": bool(item["unavailable"])})
    return {**proposed_training(state), "problem_type": "classification", "modality": "image",
            "profile": evidence.get("profile"), "selection_reason": out.get("reason"),
            "model_options": HP.with_specs(options, "vision", "classification"),
            "metrics": evidence.get("metrics", []), "rows": evidence.get("rows"),
            "budget_range": [support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES],
            "notes": evidence.get("notes", []), "features": context.features_report(state),
            "remote": _remote_payload(state, evidence)}


def validate_training(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("models", "metric", "budget_minutes", "hyperparams", "where", "remote_consent")
    plan = {**proposed_training(state), **{k: v for k, v in (edits or {}).items() if k in keys and v is not None}}
    _, evidence = _selection(state)
    shortlist = {s["algorithm"]: s for s in evidence.get("shortlist", [])}
    errors = []
    models = list(dict.fromkeys(plan["models"] or []))
    if not models:
        errors.append({"column": "models", "reason": "choose at least one model"})
    for key in models:
        if key not in shortlist:
            errors.append({"column": key, "reason": f"'{key}' is not an image model of the approved backbones"})
        elif shortlist[key]["unavailable"]:
            errors.append({"column": key, "reason": f"{shortlist[key]['label']} cannot run: "
                                                    f"{shortlist[key]['unavailable']}"})
    plan["models"] = models
    if plan["metric"] not in evidence.get("metrics", []):
        errors.append({"column": "metric", "reason": f"metric must be one of {evidence.get('metrics', [])}"})
    if not _number(plan["budget_minutes"], support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES):
        errors.append({"column": "budget_minutes",
                       "reason": f"budget must be {support.MIN_BUDGET_MINUTES}-{support.MAX_BUDGET_MINUTES} minutes"})
    HP.check_plan(plan, "vision", "classification", {k: s["label"] for k, s in shortlist.items()}, errors)
    remote_plan.validate_where(state, plan, lambda k: _capable(shortlist, k), "the fine-tuned image models", errors)
    for key in models:
        if vision_models.is_finetuned(key) and plan["where"].get(key) != "kaggle":
            errors.append({"column": f"where.{key}",
                           "reason": f"{shortlist.get(key, {}).get('label', key)} needs a GPU: choose Kaggle GPU for it"})
    images = evidence.get("rows") or 0
    limit = get_settings().image_zip_max_images
    if any(v == "kaggle" for v in plan["where"].values()) and images > limit:
        errors.append({"column": "where", "reason": f"{images:,} images is more than the {limit:,} a Kaggle run takes"})
    return plan, errors


# --- clusters --------------------------------------------------------------------------

def proposed_clusters(state) -> dict:
    explore = output(state, "vision_explore")
    return {"k": explore.get("suggested_k"), "names": {}, "outlier_share": explore.get("outlier_share",
                                                                                         X.DEFAULT_OUTLIER_SHARE)}


def clusters_payload(state) -> dict:
    return {"message": "Choose how many groups to keep, name them, and how many odd images to flag",
            **output(state, "vision_explore")}


def validate_clusters(state, edits: dict | None) -> tuple[dict, list[dict]]:
    explore = output(state, "vision_explore")
    plan = {**proposed_clusters(state), **{k: v for k, v in (edits or {}).items()
                                           if k in ("k", "names", "outlier_share") and v is not None}}
    errors = []
    k = plan["k"]
    if not isinstance(k, int) or isinstance(k, bool) or str(k) not in explore.get("by_k", {}):
        return plan, [{"column": "k", "reason": f"k must be one of {[r['k'] for r in explore.get('scan', [])]}"}]
    names = {}
    for group, name in (plan.get("names") or {}).items():
        if not str(group).isdigit() or not 0 <= int(group) < k:
            errors.append({"column": str(group), "reason": f"group {group} does not exist for k = {k}"})
            continue
        name = " ".join(str(name or "").split())
        if len(name) > MAX_NAME:
            errors.append({"column": str(group), "reason": f"a group name has at most {MAX_NAME} characters"})
        elif name:
            names[str(group)] = name
    if not _number(plan["outlier_share"], 0, 0.2):
        errors.append({"column": "outlier_share", "reason": "the share of odd images must be 0-20%"})
    plan["names"] = names
    return plan, errors


# --- dispatch --------------------------------------------------------------------------

_KINDS = {
    "vision_review": (vision_problem.proposed, review_payload, validate_review),
    "vision_prepare_plan": (proposed_prepare, prepare_payload, validate_prepare),
    "vision_training_plan": (proposed_training, training_payload, validate_training),
    "vision_clusters": (proposed_clusters, clusters_payload, validate_clusters),
}


def proposed_plan(kind: str, state) -> dict:
    return _KINDS[kind][0](state)


def payload(kind: str, state) -> dict:
    body = _KINDS[kind][1](state)
    plan_agent = state.agents.get(PLAN_AGENT[kind]) or {}
    return {"type": "approval", "kind": kind, "plan_source": plan_agent.get("source"),
            "target_column": (state.review or {}).get("target_column"), "proposed": proposed_plan(kind, state), **body}


def validate_edit(kind: str, state, edits: dict | None):
    return _KINDS[kind][2](state, edits)
