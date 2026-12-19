"""
NLP Problem agent: what to do with the text.

    classification / regression  a target column exists (label or number)
    llm_labeling                 no target, the user names the classes; the LLM suggests labels
                                 for a sample and the human corrects them (needs data sharing on)
    topics                       no target, no classes: find groups of similar texts

Only aggregate facts go into the prompt (column names, lengths, counts), never text rows.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import NlpProblem
from app.agents.tabular.context import output
from app.ml.nlp import labeling, pretrained
from app.services import privacy


MAX_TEXT_COLUMNS = 3
MAX_EXTRAS = 10


def analyze(state) -> dict:
    profile = output(state, "nlp_profiler")
    evidence = (state.agents.get("nlp_profiler") or {}).get("evidence") or {}
    return {"text_columns": profile["text_columns"], "targets": evidence.get("targets", []),
            "extra_columns": profile.get("extra_columns", []), "language": evidence.get("language", {}),
            "rows": profile.get("rows"), "user_target": state.target_column,
            "data_sharing": privacy.llm_data_sharing(state),
            "installed": {k: pretrained.available(k) for k in pretrained.EMBEDDERS}}


def prompt(state, evidence: dict) -> str | None:
    if evidence["user_target"]:
        return None  # the user already said what to predict
    facts = {k: evidence[k] for k in ("text_columns", "targets", "extra_columns", "language", "rows")}
    return f"""You are the NLP Problem agent of an ML platform. The dataset has free-text columns.
Decide:
1. task: "classification" (predict a label column), "regression" (predict a number column) or
   "topics" (no column to predict: find groups of similar texts). Use a target only if it is
   something a text would plausibly predict (sentiment, category, priority, rating ...).
2. text_columns: the free-text columns to read (at most {MAX_TEXT_COLUMNS}).
3. target_column: the column to predict (null for topics). It must come from targets.
4. extra_features: other columns that could help (price, product type ...), never the target and
   never something only known after the label (at most {MAX_EXTRAS}).
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"task": "classification", "text_columns": ["name"], "target_column": "name or null",
  "extra_features": ["name"], "reason": "one sentence"}}"""


def _embed_model(evidence: dict) -> str:
    wants_multi = (evidence.get("language") or {}).get("language") == "other"
    return "minilm_multi" if wants_multi and evidence["installed"].get("minilm_multi") else "minilm_en"


def fallback(state, evidence: dict) -> NlpProblem:
    targets = {t["column"]: t for t in evidence["targets"]}
    target = targets.get(evidence["user_target"]) or next((t for t in evidence["targets"] if t.get("named")), None)
    texts = [c["name"] for c in evidence["text_columns"][:1]]
    if target is None:
        return NlpProblem(task="topics", text_columns=texts, embed_model=_embed_model(evidence),
                          reason="no label column: find the main topics in the text")
    extras = [c for c in evidence["extra_columns"] if c != target["column"]][:MAX_EXTRAS]
    return NlpProblem(task=target["kind"], text_columns=texts, target_column=target["column"],
                      extra_features=extras, embed_model=_embed_model(evidence),
                      reason=f"'{target['column']}' is the {'label' if target['kind'] == 'classification' else 'number'}"
                             " to predict from the text")


def validate(state, evidence: dict, plan: NlpProblem):
    rejected = []
    rules = fallback(state, evidence)
    names = {c["name"] for c in evidence["text_columns"]}
    targets = {t["column"]: t for t in evidence["targets"]}
    bad = [c for c in plan.text_columns if c not in names]
    if bad:
        rejected.append({"item": {"text_columns": bad}, "reason": "not a free-text column"})
    plan.text_columns = [c for c in dict.fromkeys(plan.text_columns) if c in names][:MAX_TEXT_COLUMNS] \
        or rules.text_columns
    if evidence["user_target"] and plan.target_column != evidence["user_target"] and \
            evidence["user_target"] in targets:
        rejected.append({"item": {"target_column": plan.target_column}, "reason": "the user named the target at start"})
        plan.task, plan.target_column = rules.task, rules.target_column
    if plan.task in ("classification", "regression"):
        target = targets.get(plan.target_column or "")
        if target is None:
            rejected.append({"item": {"target_column": plan.target_column}, "reason": "not a usable target column"})
            plan.task, plan.target_column = rules.task, rules.target_column
        elif target["kind"] != plan.task and not (plan.task == "classification" and target.get("classes")):
            rejected.append({"item": {"task": plan.task}, "reason": f"'{plan.target_column}' fits {target['kind']}"})
            plan.task = target["kind"]
    if plan.task == "llm_labeling":
        if not evidence["data_sharing"]:
            rejected.append({"item": {"task": "llm_labeling"}, "reason": privacy.SHARING_OFF})
            plan.task, plan.target_column = rules.task, rules.target_column
        elif not labeling.MIN_CLASSES <= len(plan.class_names) <= labeling.MAX_CLASSES:
            rejected.append({"item": {"class_names": plan.class_names},
                             "reason": f"name {labeling.MIN_CLASSES}-{labeling.MAX_CLASSES} classes"})
            plan.task, plan.target_column = rules.task, rules.target_column
    if plan.task in ("topics", "llm_labeling"):
        plan.target_column = None
    if plan.task != "llm_labeling":
        plan.class_names = []
    extras = [c for c in dict.fromkeys(plan.extra_features)
              if c in evidence["extra_columns"] and c != plan.target_column]
    if len(extras) != len(plan.extra_features):
        rejected.append({"item": {"extra_features": [c for c in plan.extra_features if c not in extras]},
                         "reason": "not a usable column, or it is the target (that would leak the answer)"})
    plan.extra_features = extras[:MAX_EXTRAS] if plan.task in ("classification", "regression", "llm_labeling") else []
    if not evidence["installed"].get(plan.embed_model):
        plan.embed_model = _embed_model(evidence)
    return plan, rejected


SPEC = AgentSpec(name="nlp_problem", version=1, output_model=NlpProblem, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
