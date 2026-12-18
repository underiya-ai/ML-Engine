"""
ML Problem Identification Agent.

- Target known (given at start): rules decide classification vs regression; no LLM.
- No target: the LLM proposes up to 5 candidate targets with reasons. The user confirms or
  changes the choice at the review step, so the agent never decides alone.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import ProblemIdentification, TargetCandidate
from app.agents.tabular.context import column_profiles, load_profile, output
from app.agents.tabular.rules import TARGET_NAME_PATTERN, can_be_target, problem_type_for


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    roles = {c["column"]: c["role"] for c in output(state, "column_roles").get("columns", [])}
    return {
        "columns": [{"name": c["name"], "kind": c["kind"], "unique": c.get("unique"), "role": roles.get(c["name"]),
                     "samples": (c.get("sample_values") or [])[:3]} for c in eda.get("columns", [])],
        "profiles": column_profiles(eda),
    }


def prompt(state, evidence: dict) -> str | None:
    if state.target_column:
        return None  # rules are enough
    return f"""You are the ML Problem Identification agent of an ML platform.
No target column was given. Propose up to 5 columns that could be the prediction target,
best first, and the problem type for each (classification or regression).
Never propose identifiers, constants, free text or dates. If no column is a sensible target,
return no candidates and problem_type "clustering".
{DATA_RULE}

{data_block([{k: v for k, v in c.items()} for c in evidence["columns"]])}

Reply with ONLY a JSON object:
{{"target_column": "best candidate or null", "problem_type": "classification|regression|clustering",
  "candidates": [{{"column": "name", "problem_type": "classification|regression", "reason": "short"}}],
  "reason": "one or two sentences"}}"""


def fallback(state, evidence: dict) -> ProblemIdentification:
    profiles = evidence["profiles"]
    if state.target_column:
        kind = problem_type_for(profiles.get(state.target_column))
        return ProblemIdentification(target_column=state.target_column, problem_type=kind,
                                     reason=f"Target given by the user; {kind} from its values.")

    candidates = [TargetCandidate(column=name, problem_type=problem_type_for(p), reason="name looks like a target")
                  for name, p in profiles.items() if TARGET_NAME_PATTERN.match(name) and can_be_target(p)]
    if not candidates:
        return ProblemIdentification(problem_type="clustering",
                                     reason="No column looks like a target; the data fits unsupervised analysis.")
    best = candidates[0]
    return ProblemIdentification(target_column=best.column, problem_type=best.problem_type,
                                 candidates=candidates[:5], reason="Suggested from column names; please confirm.")


def validate(state, evidence: dict, out: ProblemIdentification):
    profiles = evidence["profiles"]
    rejected = []

    if state.target_column:  # the user's choice always wins
        out.target_column = state.target_column

    candidates = []
    for c in out.candidates:
        if not can_be_target(profiles.get(c.column)):
            rejected.append({"item": c.model_dump(), "reason": "column missing or cannot be a target"})
            continue
        c.problem_type = problem_type_for(profiles[c.column])  # rules decide the type
        candidates.append(c)
    out.candidates = candidates

    if out.target_column and not can_be_target(profiles.get(out.target_column)):
        rejected.append({"item": {"target_column": out.target_column}, "reason": "column missing or cannot be a target"})
        out.target_column = candidates[0].column if candidates else None

    if out.target_column:
        out.problem_type = problem_type_for(profiles[out.target_column])
        if not any(c.column == out.target_column for c in out.candidates):
            out.candidates.insert(0, TargetCandidate(column=out.target_column, problem_type=out.problem_type,
                                                     reason="selected target"))
    elif out.problem_type in ("classification", "regression"):
        out.problem_type = "clustering"
    return out, rejected


SPEC = AgentSpec(name="problem_identification", version=1, output_model=ProblemIdentification, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
