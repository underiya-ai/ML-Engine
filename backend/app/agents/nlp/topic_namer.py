"""
Topic Namer agent: a short human name for each topic of the suggested k.

Data sharing off: the LLM sees only each topic's top words (aggregates of the user's text).
Data sharing on: also a few masked example texts, and it may write a 2-3 line summary per topic.
The names are explanations, shown as "AI-suggested" and editable; no number comes from here.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.nlp import context
from app.agents.schemas import TopicName, TopicNames
from app.services import privacy


MAX_NAME = 60
EXAMPLES_SHARED = 3
SNIPPET = 200


def analyze(state) -> dict:
    topics = context.output_topics(state)
    k = topics["suggested_k"]
    sharing = privacy.llm_data_sharing(state)
    cards = []
    for card in topics["by_k"][str(k)]:
        item = {"topic": card["topic"], "size": card["size"], "top_words": card["top_words"],
                "default_name": card["default_name"]}
        if sharing:
            item["examples"] = [e[:SNIPPET] for e in card["examples"][:EXAMPLES_SHARED]]
        cards.append(item)
    return {"k": k, "topics": cards, "data_sharing": sharing}


def prompt(state, evidence: dict) -> str | None:
    summaries = ('Also write "summaries": for each topic id a 2-3 line plain summary of what these texts are '
                 'about, based only on the examples.') if evidence["data_sharing"] else 'Leave "summaries" empty.'
    facts = {"topics": [{k: v for k, v in t.items() if k != "default_name"} for t in evidence["topics"]]}
    return f"""You are the Topic Namer of an ML platform. Each topic is a group of similar texts,
described by its most typical words{" and a few example texts" if evidence["data_sharing"] else ""}.
Give every topic a short, specific name (2-5 words, at most {MAX_NAME} characters) that a business user
understands, e.g. "Late delivery complaints". Do not invent facts that the words do not support.
{summaries}
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"names": [{{"topic": 0, "name": "short name"}}], "summaries": {{"0": "summary"}}}}"""


def fallback(state, evidence: dict) -> TopicNames:
    return TopicNames(names=[TopicName(topic=t["topic"], name=t["default_name"][:MAX_NAME])
                             for t in evidence["topics"]])


def validate(state, evidence: dict, out: TopicNames):
    ids = {t["topic"]: t for t in evidence["topics"]}
    names, rejected = {}, []
    for item in out.names:
        name = " ".join(item.name.split())[:MAX_NAME]
        if item.topic not in ids:
            rejected.append({"item": item.model_dump(), "reason": "unknown topic id"})
        elif not name:
            rejected.append({"item": item.model_dump(), "reason": "empty name"})
        else:
            names.setdefault(item.topic, name)
    summaries = {}
    if evidence["data_sharing"]:
        summaries = {str(t): " ".join(s.split())[:400] for t, s in out.summaries.items()
                     if str(t).isdigit() and int(t) in ids and s.strip()}
    elif out.summaries:
        rejected.append({"item": {"summaries": "..."}, "reason": "summaries need data sharing"})
    return TopicNames(names=[TopicName(topic=t, name=names.get(t, ids[t]["default_name"][:MAX_NAME]))
                             for t in sorted(ids)], summaries=summaries), rejected


SPEC = AgentSpec(name="nlp_topic_namer", version=1, output_model=TopicNames, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
