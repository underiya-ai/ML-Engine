"""
Phase 3 agent contract: LLM gateway (retry, repair, provider fallback), validation,
fallback policies and the target guard. No real LLM is called.
"""

import pandas as pd
import pytest
from pydantic import BaseModel

from app.agents.guards import check_target_preserved, split_target_actions
from app.agents.schemas import MissingValueAction, MissingValuePlan
from app.agents.tabular import missing_values
from app.core import llm
from app.core.llm import complete_json as real_complete_json  # captured before the autouse fake


class Answer(BaseModel):
    value: int


class RateLimited(Exception):
    status_code = 429


class BadRequestError(Exception):
    status_code = 400


class FakeChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return type("Msg", (), {"content": reply})()


@pytest.fixture
def providers(monkeypatch):
    chats = {}

    def install(**replies):
        for name, items in replies.items():
            chats[name] = FakeChat(items)
            monkeypatch.setitem(llm.PROVIDERS, name, lambda chat=chats[name]: chat)
        monkeypatch.setattr(llm, "configured_providers", lambda preferred="groq": list(replies))
        return chats

    return install


def test_gateway_retries_rate_limits_with_backoff(providers):
    chats = providers(groq=[RateLimited("429"), RateLimited("429"), '{"value": 7}'])
    sleeps = []
    result = real_complete_json("q", Answer, sleep=sleeps.append)
    assert result.data.value == 7 and result.provider == "groq" and result.attempts == 1
    assert sleeps == [2, 5] and len(chats["groq"].prompts) == 3


def test_gateway_asks_once_for_a_repair(providers):
    chats = providers(groq=['{"value": "seven"}', '```json\n{"value": 7}\n```'])
    result = real_complete_json("q", Answer, sleep=lambda s: None)
    assert result.data.value == 7 and result.attempts == 2
    assert "could not be used" in chats["groq"].prompts[1]


def test_gateway_falls_back_to_the_other_provider(providers):
    providers(groq=[BadRequestError("model not found")], gemini=['{"value": 3}'])
    result = real_complete_json("q", Answer, sleep=lambda s: None)
    assert result.provider == "gemini" and result.data.value == 3


def test_gateway_gives_up_on_invalid_output(providers):
    providers(groq=["not json", "still not json"])
    with pytest.raises(llm.LLMOutputInvalid):
        real_complete_json("q", Answer, sleep=lambda s: None)


def test_gateway_without_keys(monkeypatch):
    monkeypatch.setattr(llm, "configured_providers", lambda preferred="groq": [])
    with pytest.raises(llm.LLMNotConfigured):
        real_complete_json("q", Answer)


def test_transient_error_classification():
    assert llm.is_transient(RateLimited())
    assert not llm.is_transient(BadRequestError())
    assert llm.is_transient(type("APITimeoutError", (Exception,), {})())


def test_target_guard_only_allows_dropping_unlabelled_rows():
    actions = [
        {"column": "y", "action": "fill_missing"},
        {"column": "y", "action": "drop_missing_rows"},
        {"column": "x", "action": "fill_missing"},
    ]
    allowed, rejected = split_target_actions(actions, "y", "action")
    assert [a["action"] for a in allowed] == ["drop_missing_rows", "fill_missing"]
    assert len(rejected) == 1 and "target" in rejected[0]["reason"]

    check_target_preserved(["x", "y"], ["x", "y"], "y")
    with pytest.raises(RuntimeError, match="target column 'y' was removed"):
        check_target_preserved(["x", "y"], ["x"], "y")


class _State:
    target_column = "Survived"


def test_missing_value_validation_rejects_and_completes_the_plan():
    evidence = {"columns": [
        {"column": "Age", "kind": "numeric", "missing_pct": 19.9, "unique": 88, "is_target": False},
        {"column": "Embarked", "kind": "categorical", "missing_pct": 0.2, "unique": 3, "is_target": False},
        {"column": "Survived", "kind": "numeric", "missing_pct": 1.0, "unique": 2, "is_target": True},
    ]}
    plan = MissingValuePlan(actions=[
        MissingValueAction(column="Age", strategy="drop_rows"),          # 19.9% of rows: rejected
        MissingValueAction(column="Embarked", strategy="median"),        # median of a category: rejected
        MissingValueAction(column="Survived", strategy="mode"),          # filling the target: rejected
        MissingValueAction(column="Ghost", strategy="mode"),             # unknown column: rejected
    ])
    out, rejected = missing_values.validate(_State(), evidence, plan)

    assert {r["item"]["column"] for r in rejected} == {"Age", "Embarked", "Survived", "Ghost"}
    by_column = {a.column: a for a in out.actions}
    assert by_column["Age"].strategy == "median" and by_column["Age"].reason.startswith("default policy")
    assert by_column["Embarked"].strategy == "mode"
    assert by_column["Survived"].strategy == "drop_rows"
    assert "Ghost" not in by_column


def test_router_detects_a_daily_timeline():
    from app.agents.orchestrator.router import time_series_signal

    dates = pd.Series(pd.date_range("2026-01-01", periods=40, freq="D").astype(str), name="Date")
    score, evidence = time_series_signal(dates)
    assert score == 0.9 and "daily" in evidence

    irregular = pd.Series(["2026-01-01", "2026-01-02", "2026-03-15", "2026-03-16", "2026-07-01"] * 5, name="d")
    assert time_series_signal(irregular) is None
