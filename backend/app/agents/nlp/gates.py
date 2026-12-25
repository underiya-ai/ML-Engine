"""
NLP approval gates. Same contract as the other gates: approve, approve with edits, or reject;
an edit passes the same rules as an agent's plan.

    nlp_review         task, text columns, target / class names, extra columns, embedding model
    nlp_prep_plan      cleaning, masking, duplicates, minimum length
    nlp_labeling       the LLM's label suggestions, corrected by the human (llm_labeling only)
    nlp_training_plan  models, metric, time budget
    nlp_topics         number of topics and their names (topics only)
"""

from app.ml import hyperparams as HP
from app.agents import remote_plan
from app.core.config import get_settings
from app.services.remote_gpu import access as remote_access
from app.agents.nlp import context, problem as nlp_problem
from app.agents.tabular import training_support as support
from app.agents.tabular.context import output
from app.ml.nlp import labeling as L, pretrained
from app.ml.nlp.text import join_columns
from app.services import privacy


GATE_NODES = {
    "nlp_review": "approve_nlp_review",
    "nlp_prep_plan": "approve_nlp_prep",
    "nlp_labeling": "approve_nlp_labeling",
    "nlp_training_plan": "approve_nlp_training",
    "nlp_topics": "approve_nlp_topics",
}
PLAN_AGENT = {"nlp_review": "nlp_problem", "nlp_prep_plan": "nlp_preparation", "nlp_labeling": "nlp_labeling",
              "nlp_training_plan": "nlp_model_selection", "nlp_topics": "nlp_topic_namer"}
TASKS = ("classification", "regression", "topics", "llm_labeling")
MAX_CLASS_NAME = 40
SNIPPET = 400


def _evidence(state, agent: str) -> dict:
    return (state.agents.get(agent) or {}).get("evidence") or {}


def _number(value, low, high) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


# --- review ----------------------------------------------------------------------------

def proposed_review(state) -> dict:
    found = output(state, "nlp_problem")
    return {k: (list(found.get(k) or []) if k in ("text_columns", "class_names", "extra_features") else found.get(k))
            for k in ("task", "text_columns", "target_column", "class_names", "extra_features", "embed_model")}


def review_payload(state) -> dict:
    profile = output(state, "nlp_profiler")
    evidence = _evidence(state, "nlp_profiler")
    sharing = privacy.llm_data_sharing(state)
    tasks = [{"task": t, "disabled": t == "llm_labeling" and not sharing,
              "reason": privacy.SHARING_OFF if t == "llm_labeling" and not sharing else None} for t in TASKS]
    models = [{"key": e.key, "label": e.label, "languages": e.languages, "size_mb": e.size_mb,
               "installed": pretrained.available(e.key)} for e in pretrained.EMBEDDERS.values()]
    return {"message": "Confirm what to do with the text", "tasks": tasks, "text_options": profile["text_columns"],
            "target_options": evidence.get("targets", []), "extra_options": profile.get("extra_columns", []),
            "excluded": profile.get("excluded", {}), "language": evidence.get("language", {}),
            "embed_models": models, "data_sharing": sharing, "rows": profile.get("rows"),
            "class_limits": [L.MIN_CLASSES, L.MAX_CLASSES], "agent_reason": output(state, "nlp_problem").get("reason")}


def validate_review(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("task", "text_columns", "target_column", "class_names", "extra_features", "embed_model")
    plan = {**proposed_review(state), **{k: v for k, v in (edits or {}).items() if k in keys}}
    profile = output(state, "nlp_profiler")
    targets = {t["column"]: t for t in _evidence(state, "nlp_profiler").get("targets", [])}
    text_names = [c["name"] for c in profile["text_columns"]]
    errors = []
    task = plan.get("task")
    if task not in TASKS:
        errors.append({"column": "task", "reason": f"task must be one of {list(TASKS)}"})
    columns = list(dict.fromkeys(plan.get("text_columns") or []))
    for name in columns:
        if name not in text_names:
            errors.append({"column": name, "reason": f"'{name}' is not a free-text column"})
    if not columns or len(columns) > nlp_problem.MAX_TEXT_COLUMNS:
        errors.append({"column": "text_columns", "reason": f"choose 1-{nlp_problem.MAX_TEXT_COLUMNS} text columns"})
    target = plan.get("target_column") or None
    if task in ("classification", "regression"):
        found = targets.get(target or "")
        if found is None:
            errors.append({"column": "target_column", "reason": "choose the column to predict"})
        elif task == "regression" and found["kind"] != "regression":
            errors.append({"column": "target_column", "reason": f"'{target}' is not a number column"})
    else:
        target = None
    classes = [str(c).strip() for c in plan.get("class_names") or [] if str(c).strip()]
    classes = list(dict.fromkeys(classes))
    if task == "llm_labeling":
        if not privacy.llm_data_sharing(state):
            errors.append({"column": "task", "reason": privacy.SHARING_OFF})
        if not L.MIN_CLASSES <= len(classes) <= L.MAX_CLASSES:
            errors.append({"column": "class_names", "reason": f"name {L.MIN_CLASSES}-{L.MAX_CLASSES} classes"})
        if any(len(c) > MAX_CLASS_NAME or c == L.UNSURE for c in classes):
            errors.append({"column": "class_names", "reason": f"class names: at most {MAX_CLASS_NAME} characters, "
                                                              f"and not '{L.UNSURE}'"})
    else:
        classes = []
    extras = list(dict.fromkeys(plan.get("extra_features") or [])) if task != "topics" else []
    for name in extras:
        if name not in profile.get("extra_columns", []):
            errors.append({"column": name, "reason": f"'{name}' cannot be used as an extra column"})
        if name == target:
            errors.append({"column": name, "reason": "the target can never be a feature (that would leak the answer)"})
    model = plan.get("embed_model")
    installed = {k for k in pretrained.EMBEDDERS if pretrained.available(k)}
    if model not in pretrained.EMBEDDERS:
        errors.append({"column": "embed_model", "reason": f"choose one of {list(pretrained.EMBEDDERS)}"})
    elif installed and model not in installed:
        errors.append({"column": "embed_model", "reason": pretrained.missing_reason(model)})
    plan.update(task=task, text_columns=columns, target_column=target, class_names=classes, extra_features=extras)
    return plan, errors


# --- preparation -----------------------------------------------------------------------

PREP_KEYS = ("strip_html", "mask_urls", "mask_emails", "mask_phones", "mask_names", "drop_duplicates", "min_chars")


def proposed_prep(state) -> dict:
    plan = output(state, "nlp_preparation")
    return {k: plan.get(k) for k in PREP_KEYS}


def prep_payload(state) -> dict:
    evidence = _evidence(state, "nlp_preparation")
    return {"message": "Choose how the text is cleaned before any model sees it", "counts": evidence,
            "ner_available": evidence.get("ner_available", False), "supervised": evidence.get("supervised", False),
            "names_note": "Names are masked on a best-effort basis: the small name model misses some.",
            "agent_reason": output(state, "nlp_preparation").get("reason")}


def validate_prep(state, edits: dict | None) -> tuple[dict, list[dict]]:
    plan = {**proposed_prep(state), **{k: v for k, v in (edits or {}).items() if k in PREP_KEYS and v is not None}}
    evidence = _evidence(state, "nlp_preparation")
    errors = []
    for key in PREP_KEYS[:-1]:
        if not isinstance(plan[key], bool):
            errors.append({"column": key, "reason": "must be true or false"})
    if not isinstance(plan["min_chars"], int) or isinstance(plan["min_chars"], bool) or \
            not 0 <= plan["min_chars"] <= 200:
        errors.append({"column": "min_chars", "reason": "minimum length must be 0-200 characters"})
    if plan["mask_names"] is True and not evidence.get("ner_available"):
        errors.append({"column": "mask_names", "reason": "the name model is not installed"})
    if plan["drop_duplicates"] is False and evidence.get("supervised"):
        errors.append({"column": "drop_duplicates", "reason": "duplicates in train and test would inflate the score"})
    return plan, errors


# --- labelling ---------------------------------------------------------------------------

def _labeling_plan(state, labels: dict) -> dict:
    out = output(state, "nlp_labeling")
    given = [l for l in labels.values() if l]
    final = {r: l for r, l in labels.items() if l}
    return {"labels": labels, "agreement": L.agreement(out.get("suggested", {}), final),
            "counts": {c: given.count(c) for c in out.get("classes", [])}}


def proposed_labeling(state) -> dict:
    out = output(state, "nlp_labeling")
    return _labeling_plan(state, {r: (l if l != L.UNSURE else None) for r, l in out.get("suggested", {}).items()})


def labeling_payload(state) -> dict:
    out = output(state, "nlp_labeling")
    frame = context.load_prepared(state)
    texts = join_columns(frame, context.choice(state)["text_columns"])
    rows = [{"row": int(r), "text": str(texts.iloc[int(r)])[:SNIPPET], "suggested": out["suggested"].get(str(r))}
            for r in out.get("rows", []) if int(r) < len(texts)]
    return {"message": "Check the suggested labels: fix wrong ones, label the unsure ones, or leave a row empty "
                       "to skip it. Only the labels you approve are used for training.",
            "classes": out.get("classes", []), "rows": rows, "min_labelled": L.MIN_LABELLED,
            "unsure": L.UNSURE}


def validate_labeling(state, edits: dict | None) -> tuple[dict, list[dict]]:
    out = output(state, "nlp_labeling")
    plan = {**proposed_labeling(state), **{k: v for k, v in (edits or {}).items() if k == "labels"}}
    classes, sample = set(out.get("classes", [])), {str(r) for r in out.get("rows", [])}
    errors, labels = [], {}
    for row, label in (plan.get("labels") or {}).items():
        row = str(row)
        if row not in sample:
            errors.append({"column": row, "reason": "not a row of the labelling sample"})
        elif label in (None, "", L.UNSURE):
            labels[row] = None
        elif label not in classes:
            errors.append({"column": row, "reason": f"'{label}' is not one of the classes"})
        else:
            labels[row] = label
    plan = _labeling_plan(state, labels)
    given = sum(plan["counts"].values())
    if given < L.MIN_LABELLED:
        errors.append({"column": "labels", "reason": f"label at least {L.MIN_LABELLED} rows ({given} so far)"})
    if sum(1 for n in plan["counts"].values() if n >= 2) < 2:
        errors.append({"column": "labels", "reason": "at least two classes need two or more rows each"})
    return plan, errors


# --- training --------------------------------------------------------------------------

def _selection(state) -> tuple[dict, dict]:
    return output(state, "nlp_model_selection"), _evidence(state, "nlp_model_selection")


def proposed_training(state) -> dict:
    out, evidence = _selection(state)
    return {"models": [m["algorithm"] for m in out.get("models", [])],
            "metric": out.get("metric") or evidence.get("default_metric"),
            "budget_minutes": support.DEFAULT_BUDGET_MINUTES, "hyperparams": {}, "where": {}, "remote_consent": False}


REMOTE_SUGGEST_SECONDS = 180     # suggest the remote GPU when fine-tuning on CPU is estimated longer than this
REMOTE_NOTE = ("Runs on your own Kaggle account (free GPU quota, about 30 hours a week). Only the training texts are "
               "uploaded, already masked (links, emails, phone numbers, names), with labels as numbers, to a private "
               "dataset that is deleted after the run. The notebook downloads the pinned MiniLM from Hugging Face. "
               "Every score is computed here; the test texts never leave this server.")


def _remote_payload(state, evidence: dict) -> dict:
    setfit = [s for s in evidence.get("shortlist", []) if s["algorithm"] == "nlp_setfit" and not s["unavailable"]]
    return remote_plan.payload([s["algorithm"] for s in setfit],
                               [s["algorithm"] for s in setfit if (s.get("estimate_seconds") or 0) > REMOTE_SUGGEST_SECONDS],
                               REMOTE_NOTE, remote_access.workspace_allows(state))


def training_payload(state) -> dict:
    out, evidence = _selection(state)
    chosen = {m["algorithm"]: m.get("reason") for m in out.get("models", [])}
    options = []
    for item in evidence.get("shortlist", []):
        warning = item["unavailable"] or (f"{item['excluded_reason']}; it may not finish within the time budget"
                                          if item["excluded_reason"] else None)
        options.append({**item, "selected": item["algorithm"] in chosen, "agent_reason": chosen.get(item["algorithm"]),
                        "warning": warning, "disabled": bool(item["unavailable"])})
    return {**proposed_training(state), "problem_type": evidence.get("problem_type"), "modality": "text",
            "profile": evidence.get("profile"), "selection_reason": out.get("reason"),
            "model_options": HP.with_specs(options, "nlp", evidence.get("problem_type")),
            "metrics": evidence.get("metrics", []), "rows": evidence.get("rows"),
            "budget_range": [support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES],
            "notes": evidence.get("notes", []), "remote": _remote_payload(state, evidence)}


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
            errors.append({"column": key, "reason": f"'{key}' is not a text model for this task"})
        elif shortlist[key]["unavailable"]:
            errors.append({"column": key, "reason": f"{shortlist[key]['label']} cannot run: "
                                                    f"{shortlist[key]['unavailable']}"})
    plan["models"] = models
    if plan["metric"] not in evidence.get("metrics", []):
        errors.append({"column": "metric", "reason": f"metric must be one of {evidence.get('metrics', [])}"})
    if not _number(plan["budget_minutes"], support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES):
        errors.append({"column": "budget_minutes",
                       "reason": f"budget must be {support.MIN_BUDGET_MINUTES}-{support.MAX_BUDGET_MINUTES} minutes"})
    HP.check_plan(plan, "nlp", evidence.get("problem_type"), {k: s["label"] for k, s in shortlist.items()}, errors)
    remote_plan.validate_where(state, plan, lambda k: k == "nlp_setfit" and not (shortlist.get(k) or {}).get("unavailable"),
                               "the fine-tuned MiniLM", errors)
    rows = evidence.get("rows") or 0
    limit = get_settings().nlp_setfit_remote_max_rows
    if plan["where"].get("nlp_setfit") == "kaggle" and rows > limit:
        errors.append({"column": "where.nlp_setfit",
                       "reason": f"{rows:,} rows is more than the {limit:,} a Kaggle run can fine-tune on"})
    return plan, errors


# --- topics ------------------------------------------------------------------------------

def _names_for(state, k: int) -> dict[str, str]:
    topics = context.output_topics(state)
    defaults = {str(c["topic"]): c["default_name"] for c in topics["by_k"].get(str(k), [])}
    if k == topics.get("suggested_k"):
        ai = {str(n["topic"]): n["name"] for n in output(state, "nlp_topic_namer").get("names", [])}
        defaults.update({t: n for t, n in ai.items() if t in defaults})
    return defaults


def proposed_topics(state) -> dict:
    k = context.output_topics(state)["suggested_k"]
    return {"k": k, "names": _names_for(state, k), "summaries": output(state, "nlp_topic_namer").get("summaries") or {}}


def topics_payload(state) -> dict:
    topics = context.output_topics(state)
    namer = state.agents.get("nlp_topic_namer") or {}
    return {"message": "Choose how many topics to keep and name them", **topics,
            "ai_names": {str(n["topic"]): n["name"] for n in (namer.get("output") or {}).get("names", [])},
            "summaries": (namer.get("output") or {}).get("summaries") or {}, "names_source": namer.get("source"),
            "data_sharing": privacy.llm_data_sharing(state)}


def validate_topics(state, edits: dict | None) -> tuple[dict, list[dict]]:
    topics = context.output_topics(state)
    proposed = proposed_topics(state)
    plan = {**proposed, **{k: v for k, v in (edits or {}).items() if k in ("k", "names")}}
    if plan.get("k") != proposed["k"] and "names" not in (edits or {}):
        plan["names"] = {}  # another topic count: the proposed names belong to other topics
    errors = []
    k = plan.get("k")
    if not isinstance(k, int) or isinstance(k, bool) or str(k) not in topics["by_k"]:
        return plan, [{"column": "k", "reason": f"k must be one of {[r['k'] for r in topics['scan']]}"}]
    names = _names_for(state, k)
    for topic, name in (plan.get("names") or {}).items():
        topic = str(topic)
        if topic not in names:
            errors.append({"column": topic, "reason": f"topic {topic} does not exist for k = {k}"})
            continue
        name = " ".join(str(name or "").split())
        if not name or len(name) > 60:
            errors.append({"column": topic, "reason": "a topic name needs 1-60 characters"})
        else:
            names[topic] = name
    summaries = (output(state, "nlp_topic_namer").get("summaries") or {}) if k == topics["suggested_k"] else {}
    return {"k": k, "names": names, "summaries": summaries}, errors


# --- dispatch --------------------------------------------------------------------------

_KINDS = {
    "nlp_review": (proposed_review, review_payload, validate_review),
    "nlp_prep_plan": (proposed_prep, prep_payload, validate_prep),
    "nlp_labeling": (proposed_labeling, labeling_payload, validate_labeling),
    "nlp_training_plan": (proposed_training, training_payload, validate_training),
    "nlp_topics": (proposed_topics, topics_payload, validate_topics),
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
