"""
NLP Preparation agent: how to clean the text before any model sees it.

Evidence is counted by rules (how many rows contain HTML, links, emails, phone numbers,
duplicates, very short texts); the LLM only chooses the switches, and only sees the counts.
For supervised tasks duplicate removal cannot be switched off: the same text in train and
test would make the score look better than it is.
"""

import pandas as pd

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.nlp import context
from app.agents.schemas import NlpPrepPlan
from app.ml.nlp import text as T
from app.services.tabular_io import read_table


SAMPLE = 20_000
SHORT = 3


def _count(texts: pd.Series, pattern) -> int:
    return int(texts.str.contains(pattern, regex=True, na=False).sum())


def analyze(state) -> dict:
    review = context.choice(state)
    frame = read_table(state.file_path, encoding=state.file_encoding)
    texts = T.join_columns(frame, review["text_columns"])
    sample = texts.sample(min(SAMPLE, len(texts)), random_state=0) if len(texts) else texts
    stripped = texts.str.strip()
    ner = context.ner_model(review)
    return {"rows": int(len(texts)), "sampled": int(len(sample)),
            "html_rows": _count(sample, T.TAG_RE.pattern), "url_rows": _count(sample, T.URL_RE.pattern),
            "email_rows": _count(sample, T.EMAIL_RE.pattern), "phone_like_rows": _count(sample, T.PHONE_RE.pattern),
            "duplicates": int(stripped[stripped != ""].duplicated().sum()),
            "short_rows": int((stripped.str.len() < SHORT).sum()), "ner_available": ner is not None,
            "ner_model": ner, "supervised": review["task"] in context.SUPERVISED, "task": review["task"]}


def prompt(state, evidence: dict) -> str | None:
    facts = {k: v for k, v in evidence.items() if k != "ner_model"}
    return f"""You are the Text Preparation agent of an ML platform. Choose how to clean the text.
Switches: strip_html, mask_urls, mask_emails, mask_phones (replace with a tag such as <email>),
mask_names (replace people's names with <person>; only if ner_available), drop_duplicates,
min_chars (drop texts shorter than this; 0-200).
Masking protects personal data and usually does not hurt accuracy. Keep drop_duplicates true
for supervised tasks (duplicates in train and test inflate the score).
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"strip_html": true, "mask_urls": true, "mask_emails": true, "mask_phones": true, "mask_names": true,
  "drop_duplicates": true, "min_chars": 3, "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> NlpPrepPlan:
    return NlpPrepPlan(mask_names=evidence["ner_available"],
                       reason="mask personal data, remove duplicate and empty texts")


def validate(state, evidence: dict, plan: NlpPrepPlan):
    rejected = []
    if plan.mask_names and not evidence["ner_available"]:
        rejected.append({"item": {"mask_names": True}, "reason": "the name model is not installed"})
        plan.mask_names = False
    if evidence["supervised"] and not plan.drop_duplicates:
        rejected.append({"item": {"drop_duplicates": False},
                         "reason": "duplicates in train and test would inflate the score"})
        plan.drop_duplicates = True
    return plan, rejected


SPEC = AgentSpec(name="nlp_preparation", version=1, output_model=NlpPrepPlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
