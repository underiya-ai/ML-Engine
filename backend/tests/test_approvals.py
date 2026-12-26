"""
Phase 4 human-in-the-loop: a gate before every executor, approval records, plan edits that
go through the platform rules, reject = cancelled, retry from checkpoint, stale runs, expiry.
"""

import dataclasses
import json
import io
from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import select, update

from app.db.session import get_sessionmaker
from app.models import AgentRun, ApprovalRequest, Workflow
from app.services import workflows as workflow_service
from app.workflows import runtime

from tests.helpers import approve_plans


def _start_and_review(client, alice, columns_to_remove=("PassengerId",)):
    dataset_id = alice.upload().json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, "target_column": "Survived"},
                      headers=alice.headers()).json()
    assert run["status"] == "awaiting_approval" and run["current_step"] == "human_review"
    snap = _decide(client, alice, run["approval_id"], columns_to_remove=list(columns_to_remove))
    return dataset_id, snap


def _decide(client, user, approval_id, expect=200, **body):
    response = client.post(f"/api/v1/approvals/{approval_id}/decision", json={"action": "approve", **body},
                           headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


def _approval(client, user, approval_id):
    return client.get(f"/api/v1/approvals/{approval_id}", headers=user.headers()).json()


def _agent_counts(workflow_id) -> dict[str, int]:
    with get_sessionmaker()() as db:
        names = db.scalars(select(AgentRun.agent).where(AgentRun.workflow_id == workflow_id)).all()
    return {name: names.count(name) for name in set(names)}


# ---------------------------------------------------------------------------

def test_every_plan_waits_for_a_human_and_survives_restart(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    assert snap["status"] == "awaiting_approval" and snap["current_step"] == "approve_cleaning"
    assert snap["output_versions"] == []                       # nothing executed before approval

    pending = client.get("/api/v1/approvals", headers=alice.headers()).json()
    assert pending["total"] == 1 and pending["items"][0]["kind"] == "cleaning_plan"
    detail = _approval(client, alice, snap["approval_id"])
    assert detail["payload"]["kind"] == "cleaning_plan" and detail["payload"]["target_column"] == "Survived"
    assert any(s["column"] == "Age" and s["action"] == "fill_missing" for s in detail["payload"]["steps"])

    seen = []
    for expected in ("approve_cleaning", "approve_encoding", "approve_scaling", "approve_training"):
        assert snap["current_step"] == expected
        seen.append(snap["approval_id"])
        runtime.shutdown()                                     # "server restart" at every gate
        snap = _decide(client, alice, snap["approval_id"])
    assert snap["status"] == "completed", snap["error"]
    assert [o["stage"] for o in snap["output_versions"]] == ["cleaned", "encoded", "scaled"]
    assert set(snap["approved"]) == {"cleaning_plan", "encoding_plan", "scaling_plan", "training_plan"}

    assert client.get("/api/v1/approvals?status=all", headers=alice.headers()).json()["total"] == 5
    assert client.get("/api/v1/approvals?status=bogus", headers=alice.headers()).status_code == 422
    approved = client.get("/api/v1/approvals?status=approved", headers=alice.headers()).json()
    assert approved["total"] == 5                              # review + 4 plans
    assert {a["kind"] for a in approved["items"]} == {"review", "cleaning_plan", "encoding_plan", "scaling_plan",
                                                      "training_plan"}
    for approval_id in seen:
        record = _approval(client, alice, approval_id)
        assert record["status"] == "approved" and record["decided_by"] == alice.user["id"]
        assert record["decided_at"] is not None and record["edited"] is False

    # A closed approval cannot be decided again
    again = _decide(client, alice, seen[0], expect=409)
    assert again["error"]["code"] == "approval_closed"


def test_invalid_edits_return_reasons_and_the_run_stays_paused(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    steps = _approval(client, alice, snap["approval_id"])["payload"]["steps"]
    age = next(i for i, s in enumerate(steps) if s["column"] == "Age" and s["action"] == "fill_missing")

    bad = _decide(client, alice, snap["approval_id"], expect=400,
                  plan={"steps": [{"index": age, "method": "log1p"}, {"index": 99, "enabled": False}]})
    assert bad["error"]["code"] == "invalid_plan"
    reasons = " ".join(d["reason"] for d in bad["error"]["details"])
    assert "not allowed" in reasons and "unknown step" in reasons

    no_value = _decide(client, alice, snap["approval_id"], expect=400,
                       plan={"steps": [{"index": age, "method": "constant"}]})
    assert "needs a value" in no_value["error"]["details"][0]["reason"]

    still = client.get(f"/api/v1/workflows/{snap['id']}", headers=alice.headers()).json()
    assert still["status"] == "awaiting_approval" and still["current_step"] == "approve_cleaning"
    assert _approval(client, alice, snap["approval_id"])["status"] == "pending"

    snap = _decide(client, alice, snap["approval_id"])         # as proposed
    assert snap["current_step"] == "approve_encoding"
    bad = _decide(client, alice, snap["approval_id"], expect=400,
                  plan={"actions": [{"column": "Survived", "method": "one_hot"},
                                    {"column": "Sex", "method": "magic"}]})
    assert bad["error"]["code"] == "invalid_plan"
    assert {d["column"] for d in bad["error"]["details"]} >= {"Sex"}


def test_a_valid_edit_is_what_actually_runs(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    steps = _approval(client, alice, snap["approval_id"])["payload"]["steps"]
    age = next(i for i, s in enumerate(steps) if s["column"] == "Age" and s["action"] == "fill_missing")

    cleaning_id = snap["approval_id"]
    snap = _decide(client, alice, cleaning_id, comment="business rule: unknown age is -1",
                   plan={"steps": [{"index": age, "method": "constant", "value": "-1"}]})
    record = _approval(client, alice, cleaning_id)
    assert record["edited"] is True and record["comment"] == "business rule: unknown age is -1"
    assert any(a.get("column") == "Age" and a.get("method") == "constant" for a in record["decision"]["actions"])

    cleaned = client.get(f"/api/v1/workflows/{snap['id']}/artifacts/cleaned", headers=alice.headers())
    df = pd.read_csv(io.StringIO(cleaned.text))
    assert (df["Age"] == -1).sum() == 2                        # the two missing ages got the user's value

    encoding_id = snap["approval_id"]
    snap = _decide(client, alice, encoding_id, plan={"actions": [{"column": "Sex", "method": "label"}]})
    assert _approval(client, alice, encoding_id)["edited"] is True
    snap = approve_plans(client, alice, _decide(client, alice, snap["approval_id"]))
    assert snap["status"] == "completed", snap["error"]
    encoded = pd.read_csv(io.StringIO(
        client.get(f"/api/v1/workflows/{snap['id']}/artifacts/encoded", headers=alice.headers()).text))
    assert "Sex" in encoded.columns and "Sex_male" not in encoded.columns
    assert set(encoded["Survived"].unique()) == {0, 1}         # target untouched


def test_reject_cancels_and_keeps_earlier_versions(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    snap = _decide(client, alice, snap["approval_id"])         # cleaning approved -> v2 exists
    encoding_id = snap["approval_id"]
    response = client.post(f"/api/v1/approvals/{encoding_id}/decision",
                           json={"action": "reject", "comment": "one-hot is wrong for this data"},
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    done = response.json()["workflow"]
    assert done["status"] == "cancelled" and done["current_step"] is None
    assert done["report"]["status"] == "cancelled" and done["report"]["cancelled_at"] == "encoding_plan"
    assert [o["stage"] for o in done["output_versions"]] == ["cleaned"]
    record = _approval(client, alice, encoding_id)
    assert record["status"] == "rejected" and record["comment"] == "one-hot is wrong for this data"
    assert client.get("/api/v1/approvals", headers=alice.headers()).json()["total"] == 0
    assert client.post(f"/api/v1/workflows/{done['id']}/cancel", headers=alice.headers()).status_code == 409


def test_reject_at_review_cancels_before_any_change(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers()).json()
    done = client.post(f"/api/v1/approvals/{run['approval_id']}/decision", json={"action": "reject"},
                       headers=alice.headers()).json()["workflow"]
    assert done["status"] == "cancelled" and done["output_versions"] == []
    assert done["report"]["cancelled_at"] == "review"


def test_retry_continues_from_the_checkpoint(client, register, monkeypatch):
    import app.agents.tabular.graph as tabular_graph

    alice = register()
    _, snap = _start_and_review(client, alice)
    snap = _decide(client, alice, snap["approval_id"])         # cleaning
    original = tabular_graph.SPECS["scaling"]

    def boom(state):
        raise RuntimeError("scaler crashed")

    monkeypatch.setitem(tabular_graph.SPECS, "scaling", dataclasses.replace(original, analyze=boom))
    failed = _decide(client, alice, snap["approval_id"])       # encoding approved, scaling agent fails
    assert failed["status"] == "failed" and "scaler crashed" in failed["error"]
    assert failed["can_retry"] and failed["can_cancel"]
    before = _agent_counts(failed["id"])

    monkeypatch.setitem(tabular_graph.SPECS, "scaling", original)  # "the bug is fixed"
    retried = client.post(f"/api/v1/workflows/{failed['id']}/retry", headers=alice.headers())
    assert retried.status_code == 200, retried.text
    snap = retried.json()
    assert snap["status"] == "awaiting_approval" and snap["current_step"] == "approve_scaling"
    assert snap["retry_count"] == 1 and snap["error"] is None
    after = _agent_counts(failed["id"])
    for agent in ("data_profiler", "column_roles", "missing_values", "encoding", "approve_encoding"):
        assert after[agent] == before[agent], agent             # finished work did not run again
    assert [o["stage"] for o in snap["output_versions"]] == ["cleaned", "encoded"]

    assert client.post(f"/api/v1/workflows/{failed['id']}/retry", headers=alice.headers()).status_code == 409
    done = approve_plans(client, alice, _decide(client, alice, snap["approval_id"]))
    assert done["status"] == "completed", done["error"]


def test_stale_running_run_becomes_failed_and_retryable(client, register, monkeypatch):
    alice = register()
    _, snap = _start_and_review(client, alice)
    with get_sessionmaker()() as db:  # simulate a server that died while the run was "running"
        db.execute(update(Workflow).where(Workflow.id == snap["id"]).values(status="running"))
        db.commit()

    fresh = client.get(f"/api/v1/workflows/{snap['id']}", headers=alice.headers()).json()
    assert fresh["status"] == "running"                        # recent activity: not stale

    monkeypatch.setattr(workflow_service, "STALE_AFTER", timedelta(0))
    stale = client.get(f"/api/v1/workflows/{snap['id']}", headers=alice.headers()).json()
    assert stale["status"] == "failed" and stale["error"] == workflow_service.STALE_MESSAGE and stale["can_retry"]

    retried = client.post(f"/api/v1/workflows/{snap['id']}/retry", headers=alice.headers()).json()
    assert retried["status"] == "awaiting_approval" and retried["current_step"] == "approve_cleaning"


def test_cancel_a_paused_run(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    response = client.post(f"/api/v1/workflows/{snap['id']}/cancel", json={"comment": "wrong dataset"},
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "cancelled"
    assert _approval(client, alice, snap["approval_id"])["status"] == "cancelled"
    assert client.post(f"/api/v1/workflows/{snap['id']}/retry", headers=alice.headers()).status_code == 409


def test_expired_approval_cancels_the_run(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    with get_sessionmaker()() as db:
        db.execute(update(ApprovalRequest).where(ApprovalRequest.id == snap["approval_id"])
                   .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1)))
        db.commit()

    assert client.get("/api/v1/approvals", headers=alice.headers()).json()["total"] == 0
    assert _approval(client, alice, snap["approval_id"])["status"] == "expired"
    run = client.get(f"/api/v1/workflows/{snap['id']}", headers=alice.headers()).json()
    assert run["status"] == "cancelled"
    _decide(client, alice, snap["approval_id"], expect=409)


def test_approvals_are_tenant_isolated(client, register):
    alice, bob = register(), register()
    _, snap = _start_and_review(client, alice)
    assert client.get(f"/api/v1/approvals/{snap['approval_id']}", headers=bob.headers()).status_code == 404
    assert client.post(f"/api/v1/approvals/{snap['approval_id']}/decision", json={"action": "approve"},
                       headers=bob.headers()).status_code == 404
    assert client.get("/api/v1/approvals", headers=bob.headers()).json()["total"] == 0
    assert client.post(f"/api/v1/workflows/{snap['id']}/cancel", headers=bob.headers()).status_code == 404
    assert client.post(f"/api/v1/workflows/{snap['id']}/retry", headers=bob.headers()).status_code == 404


def test_a_column_can_be_dropped_instead_of_cleaned(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    steps = _approval(client, alice, snap["approval_id"])["payload"]["steps"]
    age = next(i for i, s in enumerate(steps) if s["column"] == "Age" and s["action"] == "fill_missing")
    assert "drop_column" in steps[age]["options"]

    snap = _decide(client, alice, snap["approval_id"], plan={"steps": [{"index": age, "method": "drop_column"}]})
    record = _approval(client, alice, _approval_id_of(client, alice, snap["id"], "cleaning_plan"))
    age_actions = [a for a in record["decision"]["actions"] if a.get("column") == "Age"]
    assert age_actions == [{**age_actions[0], "action": "drop_column"}]     # one drop, no other Age step left
    cleaned = client.get(f"/api/v1/workflows/{snap['id']}/artifacts/cleaned", headers=alice.headers())
    assert "Age" not in pd.read_csv(io.StringIO(cleaned.text)).columns

    snap = approve_plans(client, alice, snap)
    assert snap["status"] == "completed", snap["error"]               # training runs without the column


def _approval_id_of(client, user, workflow_id, kind):
    items = client.get("/api/v1/approvals?status=all", headers=user.headers()).json()["items"]
    return next(a["id"] for a in items if a["kind"] == kind and a["workflow_id"] == workflow_id)


def test_a_categorical_column_can_be_dropped_at_encoding(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    snap = _decide(client, alice, snap["approval_id"])                       # cleaning as proposed
    payload = _approval(client, alice, snap["approval_id"])["payload"]
    column = next(a["column"] for a in payload["actions"] if a["column"] in ("Ticket", "Cabin", "Embarked"))
    assert all("drop" in a["options"] for a in payload["actions"])

    bad = _decide(client, alice, snap["approval_id"], expect=400,
                  plan={"actions": [{"column": "Survived", "method": "drop"}]})
    assert bad["error"]["code"] == "invalid_plan"                            # the target stays

    encoding_id = snap["approval_id"]
    snap = _decide(client, alice, encoding_id, plan={"actions": [{"column": column, "method": "drop"}]})
    decision = _approval(client, alice, encoding_id)["decision"]["actions"]
    assert [a["method"] for a in decision if a["column"] == column] == ["drop"]
    encoded = pd.read_csv(io.StringIO(
        client.get(f"/api/v1/workflows/{snap['id']}/artifacts/encoded", headers=alice.headers()).text))
    assert not any(c == column or c.startswith(f"{column}_") for c in encoded.columns)

    snap = approve_plans(client, alice, snap)
    assert snap["status"] == "completed", snap["error"]
    with get_sessionmaker()() as db:                                         # not a training feature
        workflow = db.get(Workflow, snap["id"])
        state = workflow_service._state(workflow)
        values = workflow_service._merged(state)
    from types import SimpleNamespace
    from app.ml.data import feature_columns
    frame = pd.DataFrame(columns=["Pclass", "Sex", column, "Survived"])
    fake = SimpleNamespace(review=values.get("review"), approved=values.get("approved") or {}, target_column="Survived")
    assert column not in feature_columns(fake, frame) and "Sex" in feature_columns(fake, frame)


def test_a_numeric_column_can_be_dropped_at_scaling(client, register):
    alice = register()
    _, snap = _start_and_review(client, alice)
    snap = _decide(client, alice, snap["approval_id"])                       # cleaning
    snap = _decide(client, alice, snap["approval_id"])                       # encoding
    payload = _approval(client, alice, snap["approval_id"])["payload"]
    options = {a["column"]: a["options"] for a in payload["actions"]}
    assert "drop" in options["Fare"]
    made = [c for c in options if "_" in c and c.split("_")[0] in ("Sex", "Embarked")]
    assert all("drop" not in options[c] for c in made)                      # encoder-made columns: no drop

    scaling_id = snap["approval_id"]
    snap = _decide(client, alice, scaling_id, plan={"actions": [{"column": "Fare", "method": "drop"}]})
    scaled = pd.read_csv(io.StringIO(
        client.get(f"/api/v1/workflows/{snap['id']}/artifacts/scaled", headers=alice.headers()).text))
    assert "Fare" not in scaled.columns and "Age" in scaled.columns
    snap = approve_plans(client, alice, snap)
    assert snap["status"] == "completed", snap["error"]
