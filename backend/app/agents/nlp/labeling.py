"""
LLM-assisted labelling: the LLM suggests a label for a diverse sample of rows; the human
corrects them at the nlp_labeling gate. Runs only when the workspace allows sending data
samples to the LLM provider (checked again here, at run time).

The sample is sent in small chunks (masked text, at most MAX_CHARS characters per row). If the
LLM is unavailable, every row starts as "unsure" and the human labels them; nothing is invented.
"""

import numpy as np

from app.agents.base import DATA_RULE, AgentSpec, data_block, run_agent, step_run
from app.agents.nlp import context
from app.agents.schemas import LabelSuggestion, LabelSuggestions
from app.core.json_utils import to_jsonable
from app.ml.data import seed_for
from app.ml.nlp import featurize, labeling as L, topics
from app.ml.nlp.text import join_columns
from app.services import privacy


CHUNK = 40


def _vectors(state, texts) -> np.ndarray:
    key = context.embed_key(state)
    if key:
        return featurize.embed(texts.tolist(), key, None)
    frame = texts.to_frame("text")
    return topics.featurizer(["text"], None).fit_transform(frame)


def sample_rows(state) -> list[int]:
    frame = context.load_prepared(state)
    texts = join_columns(frame, context.choice(state)["text_columns"])
    return L.pick_sample(_vectors(state, texts), L.SAMPLE_SIZE, seed_for(state.workflow_id))


def _spec(chunk: list[dict], classes: list[str]) -> AgentSpec:
    def analyze(state) -> dict:
        return {"rows": chunk, "classes": classes}

    def prompt(state, evidence: dict) -> str:
        return f"""You are a careful annotator. Give each text exactly one label from classes, or
"{L.UNSURE}" when none fits or you are not sure. Do not guess.
{DATA_RULE}

{data_block(evidence)}

Reply with ONLY a JSON object:
{{"labels": [{{"row": 0, "label": "one of classes or {L.UNSURE}"}}], "reason": "one sentence"}}"""

    def fallback(state, evidence: dict) -> LabelSuggestions:
        return LabelSuggestions(labels=[LabelSuggestion(row=r["row"], label=L.UNSURE) for r in evidence["rows"]],
                                reason="no suggestion: label these rows yourself")

    def validate(state, evidence: dict, out: LabelSuggestions):
        allowed, rows = set(classes) | {L.UNSURE}, {r["row"] for r in evidence["rows"]}
        by_row, rejected = {}, []
        for item in out.labels:
            if item.row not in rows:
                rejected.append({"item": item.model_dump(), "reason": "not a row of this chunk"})
            elif item.label not in allowed:
                rejected.append({"item": item.model_dump(), "reason": "not one of the classes"})
                by_row[item.row] = L.UNSURE
            else:
                by_row.setdefault(item.row, item.label)
        return LabelSuggestions(labels=[LabelSuggestion(row=r, label=by_row.get(r, L.UNSURE)) for r in sorted(rows)],
                                reason=out.reason), rejected

    return AgentSpec(name="nlp_labeling", version=1, output_model=LabelSuggestions, analyze=analyze,
                     prompt=prompt, fallback=fallback, validate=validate)


def nlp_labeling(state) -> dict:
    review = context.choice(state)
    classes = list(review["class_names"])
    if not privacy.llm_data_sharing(state):
        raise PermissionError(privacy.SHARING_OFF + " LLM labelling needs it; turn it on or choose another task.")
    with step_run("nlp_labeling_sample", state) as step:
        frame = context.load_prepared(state)
        texts = join_columns(frame, review["text_columns"])
        rows = sample_rows(state)
        step.output = {"rows": len(rows), "classes": classes}
    suggested, sources = {}, []
    for start in range(0, len(rows), CHUNK):
        chunk = [{"row": int(r), "text": str(texts.iloc[r])[:L.MAX_CHARS]} for r in rows[start:start + CHUNK]]
        outcome = run_agent(_spec(chunk, classes), state)
        sources.append(outcome.source)
        suggested.update({str(item.row): item.label for item in outcome.output.labels})
    source = "llm" if all(s == "llm" for s in sources) else ("fallback" if "llm" not in sources else "mixed")
    out = {"rows": [int(r) for r in rows], "suggested": suggested, "classes": classes}
    return {"agents": {"nlp_labeling": {"source": source, "output": to_jsonable(out)}}}
