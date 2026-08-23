"""R5 tests — async run queue, the Studio worker, and triggers (needs test Postgres).

Exercises the worker's lower-level functions with the test session (not the always-on
loop, which would use its own sessions): enqueue → claim/execute → finish, schedule
due-enqueue, stale reclaim, and the inbound webhook endpoint.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.studio.models import RUN_QUEUED, RUN_RUNNING, RUN_SUCCESS
from src.studio.repository import StudioRepository
from src.studio.service import default_registry
from src.studio.worker import enqueue_due_schedules, execute_run, process_one

GRAPH = {
    "name": "wf",
    "nodes": [
        {"id": "n1", "component": "stub_source", "settings": {"count": 3}},
        {"id": "n2", "component": "stub_transform"},
        {"id": "n3", "component": "stub_sink"},
    ],
    "edges": [
        {"from": "n1", "from_port": "items", "to": "n2", "to_port": "in"},
        {"from": "n2", "from_port": "out", "to": "n3", "to_port": "in"},
    ],
}


def _utc(hours: float = 0) -> datetime:
    return datetime.now(timezone.utc) + timedelta(hours=hours)


@pytest.mark.asyncio
async def test_enqueue_then_worker_executes(db_session):
    repo = StudioRepository(db_session)
    wf, version = await repo.create_workflow("QUANTSOFT", "bg", GRAPH)

    run = await repo.enqueue_run(version.id, "QUANTSOFT")
    assert run.status == RUN_QUEUED

    did = await process_one(db_session, default_registry())
    assert did is True

    done = await repo.get_run(run.id, "QUANTSOFT")
    assert done.status == RUN_SUCCESS
    assert done.result == "sum=12 items=[2, 4, 6]"
    assert [t["node"] for t in done.node_trace] == ["n1", "n2", "n3"]


@pytest.mark.asyncio
async def test_process_one_empty_queue(db_session):
    assert await process_one(db_session, default_registry()) is False


@pytest.mark.asyncio
async def test_schedule_enqueues_and_advances(db_session):
    repo = StudioRepository(db_session)
    wf, version = await repo.create_workflow("QUANTSOFT", "sched", GRAPH)
    # due now (next_run in the past), enabled
    await repo.set_trigger(
        wf,
        trigger_type="schedule",
        config={"interval_seconds": 3600},
        enabled=True,
        webhook_token=None,
        next_run_at=_utc(-1),
    )

    n = await enqueue_due_schedules(db_session)
    assert n == 1
    # the schedule clock advanced into the future
    assert wf.schedule_next_run_at > _utc(0)
    # and a queued run now exists → the worker will run it
    assert await process_one(db_session, default_registry()) is True


@pytest.mark.asyncio
async def test_reclaim_stale_run_requeues(db_session):
    repo = StudioRepository(db_session)
    wf, version = await repo.create_workflow("QUANTSOFT", "stale", GRAPH)
    run = await repo.enqueue_run(version.id, "QUANTSOFT")
    # simulate a crashed worker: mark running with an old started_at
    run.status = RUN_RUNNING
    run.started_at = _utc(-2)
    await db_session.commit()

    reclaimed = await repo.reclaim_stale_runs(older_than_seconds=1800)
    assert reclaimed == 1
    again = await repo.get_run(run.id, "QUANTSOFT")
    assert again.status == RUN_QUEUED


@pytest.mark.asyncio
async def test_webhook_triggers_a_run(client, auth_headers, db_session):
    repo = StudioRepository(db_session)
    wf, version = await repo.create_workflow("QUANTSOFT", "hooked", GRAPH)
    await repo.set_trigger(
        wf,
        trigger_type="webhook",
        config={},
        enabled=True,
        webhook_token="tok_test_123",
        next_run_at=None,
    )

    resp = await client.post("/api/v1/studio/hooks/tok_test_123")
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == RUN_QUEUED
    # the run is retrievable and queued
    run = await repo.get_run(__import__("uuid").UUID(body["run_id"]), "QUANTSOFT")
    assert run is not None and run.status == RUN_QUEUED


@pytest.mark.asyncio
async def test_webhook_unknown_token_404(client):
    resp = await client.post("/api/v1/studio/hooks/nope")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_workflow_runs(client, auth_headers, db_session):
    repo = StudioRepository(db_session)
    wf, version = await repo.create_workflow("QUANTSOFT", "history", GRAPH)
    await repo.enqueue_run(version.id, "QUANTSOFT")
    await repo.enqueue_run(version.id, "QUANTSOFT")

    resp = await client.get(f"/api/v1/studio/workflows/{wf.id}/runs", headers=auth_headers)
    assert resp.status_code == 200, resp.text
    runs = resp.json()["runs"]
    assert len(runs) == 2
    assert all(r["status"] == RUN_QUEUED for r in runs)
