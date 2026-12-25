"""
Every approval gate of every specialist, in one place.

Services (approvals, workflows) use this module instead of importing one specialist's gates,
so adding a specialist means adding its kinds here, not changing the services.
"""

from typing import Callable

from langgraph.types import interrupt

from app.agents.base import step_run
from app.agents.anomaly import gates as anomaly
from app.agents.graph import gates as graph
from app.agents.nlp import gates as nlp
from app.agents.tabular import gates as tabular
from app.agents.timeseries import gates as timeseries
from app.agents.vision import gates as vision


GATE_NODES = {**tabular.GATE_NODES, **timeseries.GATE_NODES, **anomaly.GATE_NODES, **nlp.GATE_NODES,
              **graph.GATE_NODES, **vision.GATE_NODES}


def _module(kind: str):
    if kind in vision.GATE_NODES:
        return vision
    if kind in graph.GATE_NODES:
        return graph
    if kind in nlp.GATE_NODES:
        return nlp
    if kind in anomaly.GATE_NODES:
        return anomaly
    if kind in timeseries.GATE_NODES:
        return timeseries
    if kind in tabular.GATE_NODES:
        return tabular
    raise ValueError(f"Unknown approval kind '{kind}'")


def validate_edit(kind: str, state, edits: dict | None):
    return _module(kind).validate_edit(kind, state, edits)


def proposed_plan(kind: str, state):
    return _module(kind).proposed_plan(kind, state)


def payload(kind: str, state) -> dict:
    return _module(kind).payload(kind, state)


def gate_node(kind: str, on_approve: Callable[[object, dict], dict] | None = None):
    """
    A gate: pause with the payload, then apply the human's decision. on_approve(state, plan)
    may return extra state updates (the time-series review sets the target this way).
    """
    name = GATE_NODES[kind]

    def node(state) -> dict:
        decision = interrupt(payload(kind, state))
        tabular.require_decision(decision, kind)
        comment = decision.get("comment")
        with step_run(name, state, source="human") as step:
            if decision.get("action") == "reject":
                step.output = {"action": "reject", "comment": comment}
                return {"cancelled": {"at": kind, "comment": comment}}
            final, errors = validate_edit(kind, state, decision.get("plan"))
            if errors:  # the service validates first, so this only happens if the data changed in between
                raise ValueError(f"Approval edit for {kind} is invalid: {errors}")
            edited = final != proposed_plan(kind, state)
            step.output = {"action": "approve", "edited": edited, "actions": final, "comment": comment}
        updates = {"approved": {kind: {"actions": final, "edited": edited, "comment": comment}}}
        if on_approve:
            updates.update(on_approve(state, final))
        return updates

    node.__name__ = name
    return node
