"""DB-backed integration tests for the Studio REST surface (needs test Postgres).

Exercises the full R1 persistence path — save a workflow, list it, and run its
current version — through the router + repository + database, plus the DB-free
validate/run endpoints. Runs with AUTH_ENABLED=false (dev firm), like the other
router tests.
"""

from __future__ import annotations

import pytest

LINEAR_GRAPH = {
    "name": "stub_demo",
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


@pytest.mark.asyncio
async def test_components_catalog(client, auth_headers):
    resp = await client.get("/api/v1/studio/components", headers=auth_headers)
    assert resp.status_code == 200
    names = {c["name"] for c in resp.json()["components"]}
    assert {"stub_source", "stub_transform", "stub_sink"} <= names


@pytest.mark.asyncio
async def test_validate_endpoint_flags_bad_graph(client, auth_headers):
    bad = {"graph": {"name": "x", "nodes": [{"id": "n1", "component": "nope"}], "edges": []}}
    resp = await client.post("/api/v1/studio/validate", headers=auth_headers, json=bad)
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    assert any(e["code"] == "unknown_component" for e in body["errors"])


@pytest.mark.asyncio
async def test_run_inline_endpoint(client, auth_headers):
    resp = await client.post(
        "/api/v1/studio/run", headers=auth_headers, json={"graph": LINEAR_GRAPH}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["result"] == "sum=12 items=[2, 4, 6]"


@pytest.mark.asyncio
async def test_save_list_and_run_workflow_persisted(client, auth_headers):
    # save (persists workflow + version 1)
    save = await client.post(
        "/api/v1/studio/workflows",
        headers=auth_headers,
        json={"name": "My Alert", "graph": LINEAR_GRAPH},
    )
    assert save.status_code == 201, save.text
    wf_id = save.json()["id"]
    assert save.json()["version"] == 1

    # list — the new workflow shows up for the firm
    listed = await client.get("/api/v1/studio/workflows", headers=auth_headers)
    assert listed.status_code == 200
    ids = {w["id"] for w in listed.json()["workflows"]}
    assert wf_id in ids

    # run the saved version — persists a run and returns the result
    run = await client.post(
        f"/api/v1/studio/workflows/{wf_id}/run", headers=auth_headers
    )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["status"] == "success"
    assert body["result"] == "sum=12 items=[2, 4, 6]"
    assert "run_id" in body
    assert [t["node"] for t in body["node_trace"]] == ["n1", "n2", "n3"]


@pytest.mark.asyncio
async def test_save_rejects_invalid_graph(client, auth_headers):
    bad = {"name": "bad", "graph": {"name": "x", "nodes": [{"id": "n1", "component": "nope"}], "edges": []}}
    resp = await client.post("/api/v1/studio/workflows", headers=auth_headers, json=bad)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_get_workflow_returns_graph_with_positions(client, auth_headers):
    """Reopen path: GET a saved workflow returns its graph, incl. node positions."""
    graph = {
        "name": "positioned",
        "nodes": [
            {"id": "n1", "component": "stub_source", "settings": {"count": 2}, "position": {"x": 10, "y": 20}},
            {"id": "n2", "component": "stub_sink", "position": {"x": 300, "y": 20}},
        ],
        "edges": [{"from": "n1", "from_port": "items", "to": "n2", "to_port": "in"}],
    }
    save = await client.post(
        "/api/v1/studio/workflows", headers=auth_headers, json={"name": "Positioned", "graph": graph}
    )
    assert save.status_code == 201, save.text
    wf_id = save.json()["id"]

    got = await client.get(f"/api/v1/studio/workflows/{wf_id}", headers=auth_headers)
    assert got.status_code == 200, got.text
    body = got.json()
    assert body["name"] == "Positioned"
    assert body["version"] == 1
    g = body["graph"]
    assert {n["id"] for n in g["nodes"]} == {"n1", "n2"}
    n1 = next(n for n in g["nodes"] if n["id"] == "n1")
    assert n1["position"] == {"x": 10, "y": 20}  # layout persisted round-trips
    assert len(g["edges"]) == 1


@pytest.mark.asyncio
async def test_get_workflow_404_for_unknown(client, auth_headers):
    import uuid

    resp = await client.get(f"/api/v1/studio/workflows/{uuid.uuid4()}", headers=auth_headers)
    assert resp.status_code == 404
