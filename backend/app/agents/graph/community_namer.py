"""
Community Namer agent: a short human name for each community of the suggested resolution.

The LLM sees only aggregates: each community's size and its distinctive node-table traits
("city = Pune (62% vs 20% overall)"). Never node ids. Names are explanations, shown as
"AI-suggested" and editable; no number comes from here.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import CommunityName, CommunityNames
from app.agents.tabular.context import output


MAX_NAME = 60


def analyze(state) -> dict:
    found = output(state, "graph_insights")
    resolution = found["suggested_resolution"]
    return {"resolution": resolution,
            "communities": [{k: c.get(k) for k in ("community", "size", "internal_share", "traits", "default_name")}
                            for c in found["by_resolution"][str(resolution)]]}


def prompt(state, evidence: dict) -> str | None:
    if not any(c.get("traits") for c in evidence["communities"]):
        return None  # nothing to name them by: the rules names stay
    facts = {"communities": [{k: v for k, v in c.items() if k != "default_name"} for c in evidence["communities"]]}
    return f"""You are the Community Namer of an ML platform. Each community is a group of closely linked nodes
in a graph, described by its size and what makes its members different from the rest (traits).
Give every community a short, specific name (2-5 words, at most {MAX_NAME} characters) that a business user
understands, e.g. "Pune sellers". Base names only on the traits; if a community has no traits, use
"Community <id + 1>".
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"names": [{{"community": 0, "name": "short name"}}]}}"""


def fallback(state, evidence: dict) -> CommunityNames:
    return CommunityNames(names=[CommunityName(community=c["community"], name=c["default_name"][:MAX_NAME])
                                 for c in evidence["communities"]])


def validate(state, evidence: dict, out: CommunityNames):
    ids = {c["community"]: c for c in evidence["communities"]}
    names, rejected = {}, []
    for item in sorted(out.names, key=lambda i: i.community):  # largest community first
        name = " ".join(item.name.split())[:MAX_NAME]
        if item.community not in ids:
            rejected.append({"item": item.model_dump(), "reason": "unknown community id"})
        elif not name:
            rejected.append({"item": item.model_dump(), "reason": "empty name"})
        elif item.community in names:
            continue
        elif name.lower() in {n.lower() for n in names.values()}:
            # Two groups with one name would read as one group (communities come largest first)
            rejected.append({"item": item.model_dump(), "reason": "name already used by a larger community"})
        else:
            names[item.community] = name
    final, used = [], set()
    for c in sorted(ids):
        name = names.get(c) or ids[c]["default_name"][:MAX_NAME]
        base, n = name, 2
        while name.lower() in used:
            name, n = f"{base[:MAX_NAME - 4]} ({n})", n + 1
        used.add(name.lower())
        final.append(CommunityName(community=c, name=name))
    return CommunityNames(names=final), rejected


SPEC = AgentSpec(name="graph_community_namer", version=1, output_model=CommunityNames, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
