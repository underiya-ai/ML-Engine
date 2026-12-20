"""
Phase 5 background jobs: the API only queues work, a worker runs it. Heartbeats give a
dead worker's job to another worker; Stop and shutdown are honoured between steps.
"""

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select, update

from app import worker
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.jobs import queue, signals
from app.models import AgentRun, Job


@pytest.fixture
def queued_mode(monkeypatch):
    """Like production: the API only queues; tests call the worker by hand."""
    monkeypatch.setattr(get_settings(), "run_jobs_inline", False)
    yield
    signals.SHUTDOWN.clear()


def _start(client, alice):
    dataset_id = alice.upload().json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, "target_column": "Survived"},
                           headers=alice.headers())
    assert response.status_code == 201, response.text
    return response.json()


def _get(client, alice, run_id):
    return client.get(f"/api/v1/workflows/{run_id}", headers=alice.headers()).json()


def _jobs(run_id) -> list[Job]:
    with get_sessionmaker()() as db:
        return db.scalars(select(Job).where(Job.workflow_id == run_id).order_by(Job.created_at)).all()


def _count(run_id, agent) -> int:
    with get_sessionmaker()() as db:
        return len(db.scalars(select(AgentRun).where(AgentRun.workflow_id == run_id, AgentRun.agent == agent)).all())


def test_api_only_queues_and_a_worker_runs_it(client, register, queued_mode):
    alice = register()
    run = _start(client, alice)
    assert run["status"] == "queued" and run["job"]["status"] == "queued"
    assert run["interrupt"] is None and run["agent_runs"] == []

    assert worker.run_once("test-worker") is True
    run = _get(client, alice, run["id"])
    assert run["status"] == "awaiting_approval" and run["current_step"] == "human_review"
    assert run["job"]["status"] == "succeeded" and run["job"]["worker"] is None
    assert worker.run_once("test-worker") is False              # nothing left

    # A decision is a new job too
    decided = client.post(f"/api/v1/approvals/{run['approval_id']}/decision", json={"action": "approve"},
                          headers=alice.headers()).json()["workflow"]
    assert decided["status"] == "queued"
    # The checkpoint still holds the answered question until a worker resumes the graph: it must
    # not be offered again (the page showed the old gate with a live "Start training" button)
    waiting = _get(client, alice, run["id"])
    assert waiting["interrupt"] is None and waiting["approval_id"] is None
    again = client.post(f"/api/v1/approvals/{run['approval_id']}/decision", json={"action": "approve"},
                        headers=alice.headers())
    assert again.status_code in (400, 409)                       # deciding twice is refused
    worker.run_once("test-worker")
    assert _get(client, alice, run["id"])["current_step"] == "approve_cleaning"

    events = client.get(f"/api/v1/workflows/{run['id']}/events", headers=alice.headers()).json()
    messages = [e["message"] for e in events]
    assert any("data_profiler started" in m for m in messages)
    assert any(m.startswith("Waiting for your approval") for m in messages)
    newer = client.get(f"/api/v1/workflows/{run['id']}/events?after={events[-3]['seq']}",
                       headers=alice.headers()).json()
    assert [e["seq"] for e in newer] == [e["seq"] for e in events[-2:]]


def test_cancel_a_queued_run(client, register, queued_mode):
    alice = register()
    run = _start(client, alice)
    cancelled = client.post(f"/api/v1/workflows/{run['id']}/cancel", headers=alice.headers()).json()
    assert cancelled["status"] == "cancelled" and cancelled["job"]["status"] == "cancelled"
    assert worker.run_once("test-worker") is False
    assert _count(run["id"], "data_profiler") == 0


def test_dead_worker_job_is_picked_up_by_another(client, register, queued_mode):
    alice = register()
    run = _start(client, alice)
    with get_sessionmaker()() as db:  # a worker claims it and then "dies" (no more heartbeats)
        job = queue.claim(db, "dead-worker")
        db.execute(update(Job).where(Job.id == job.id)
                   .values(heartbeat_at=datetime.now(timezone.utc) - timedelta(minutes=10)))
        db.commit()
    assert worker.run_once("test-worker") is False              # still "running" for the dead worker

    worker.sweep()                                              # heartbeat too old: back to the queue
    assert _jobs(run["id"])[0].status == "queued"
    assert worker.run_once("test-worker") is True
    run = _get(client, alice, run["id"])
    assert run["status"] == "awaiting_approval" and run["job"]["attempts"] == 2


def test_job_gives_up_after_max_attempts(client, register, queued_mode):
    alice = register()
    run = _start(client, alice)
    with get_sessionmaker()() as db:
        job = queue.claim(db, "dead-worker")
        db.execute(update(Job).where(Job.id == job.id).values(
            attempts=job.max_attempts, heartbeat_at=datetime.now(timezone.utc) - timedelta(minutes=10)))
        db.commit()
    worker.sweep()
    run = _get(client, alice, run["id"])
    assert run["status"] == "failed" and "stopped repeatedly" in run["error"] and run["can_retry"]
    assert run["job"]["status"] == "failed"


def test_stop_while_running_keeps_finished_work(client, register, queued_mode, monkeypatch):
    import app.agents.tabular.graph as tabular_graph

    original = tabular_graph.SPECS["data_quality"]

    def quality_then_stop(state):
        signals.request_cancel(state.workflow_id)               # what the heartbeat does after Stop
        return original.analyze(state)

    monkeypatch.setitem(tabular_graph.SPECS, "data_quality", dataclasses.replace(original, analyze=quality_then_stop))
    alice = register()
    run = _start(client, alice)
    worker.run_once("test-worker")

    run = _get(client, alice, run["id"])
    assert run["status"] == "cancelled" and run["job"]["status"] == "cancelled"
    assert _count(run["id"], "data_profiler") == 1 and _count(run["id"], "data_quality") == 1
    assert _count(run["id"], "problem_identification") == 0     # stopped before the next steps
    assert any("stopped" in e["message"].lower() for e in
               client.get(f"/api/v1/workflows/{run['id']}/events", headers=alice.headers()).json())


def test_worker_shutdown_requeues_and_continues_from_checkpoint(client, register, queued_mode, monkeypatch):
    import app.agents.tabular.graph as tabular_graph

    original = tabular_graph.SPECS["data_quality"]

    def quality_then_shutdown(state):
        signals.SHUTDOWN.set()                                  # Ctrl+C / service stop arrives mid-run
        return original.analyze(state)

    monkeypatch.setitem(tabular_graph.SPECS, "data_quality",
                        dataclasses.replace(original, analyze=quality_then_shutdown))
    alice = register()
    run = _start(client, alice)
    worker.run_once("worker-a")
    run = _get(client, alice, run["id"])
    assert run["status"] == "queued" and run["job"]["status"] == "queued" and run["job"]["attempts"] == 0

    signals.SHUTDOWN.clear()
    monkeypatch.setitem(tabular_graph.SPECS, "data_quality", original)
    worker.run_once("worker-b")                                 # e.g. after the service restarts
    run = _get(client, alice, run["id"])
    assert run["status"] == "awaiting_approval"
    assert _count(run["id"], "data_profiler") == 1              # finished work was not repeated


def test_events_are_tenant_isolated(client, register):
    alice, bob = register(), register()
    run = _start(client, alice)
    assert client.get(f"/api/v1/workflows/{run['id']}/events", headers=bob.headers()).status_code == 404


def test_a_dataset_with_a_running_pipeline_cannot_be_deleted(client, register, queued_mode):
    alice = register()
    run = _start(client, alice)
    assert _jobs(run["id"])[0].status == "queued"
    dataset_id = run["dataset_id"]
    response = client.delete(f"/api/v1/datasets/{dataset_id}", headers=alice.headers())
    assert response.status_code == 409 and "Stop it first" in response.text
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).status_code == 200
    with get_sessionmaker()() as db:                     # finished (here: cancelled): delete works
        db.execute(update(Job).where(Job.workflow_id == run["id"]).values(status="cancelled"))
        db.commit()
    assert client.delete(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).status_code == 204
