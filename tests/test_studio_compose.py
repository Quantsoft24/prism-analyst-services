"""AI-composer tests — the generate→validate→repair loop, driven by a deterministic
fake generator (no live LLM). DB-free and network-free.
"""

from __future__ import annotations

import json

from src.studio.ai.architect import build_catalog, compose
from src.studio.service import default_registry

GOOD_GRAPH = {
    "name": "g",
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
BAD_GRAPH = {"name": "g", "nodes": [{"id": "n1", "component": "does_not_exist"}], "edges": []}


def _gen_sequence(outputs: list[str]):
    """A fake generator that returns each output in turn (last repeats)."""
    calls = {"i": 0, "seen_errors": []}

    async def gen(prompt: str, catalog: str, prior_errors):
        calls["seen_errors"].append(prior_errors)
        i = min(calls["i"], len(outputs) - 1)
        calls["i"] += 1
        return outputs[i]

    return gen, calls


def test_build_catalog_lists_components():
    text = build_catalog(default_registry())
    assert "stub_source" in text and "stub_sink" in text
    assert "items:Table" in text  # ports surfaced to the LLM


async def test_compose_valid_first_try():
    gen, _ = _gen_sequence([json.dumps(GOOD_GRAPH)])
    res = await compose("make a demo", default_registry(), generator=gen)
    assert res.status == "ok"
    assert res.attempts == 1
    assert res.graph is not None
    # auto-layout assigned left-to-right positions
    positions = {n["id"]: n["position"] for n in res.graph["nodes"]}
    assert positions["n1"]["x"] < positions["n2"]["x"] < positions["n3"]["x"]
    # edges use the "from" alias (backend/frontend graph shape)
    assert res.graph["edges"][0]["from"] == "n1"


async def test_compose_repairs_invalid_then_valid():
    gen, calls = _gen_sequence([json.dumps(BAD_GRAPH), json.dumps(GOOD_GRAPH)])
    res = await compose("make a demo", default_registry(), generator=gen)
    assert res.status == "ok"
    assert res.attempts == 2
    # the second call received the first attempt's errors to repair
    assert calls["seen_errors"][1] is not None
    assert any(e["code"] == "unknown_component" for e in calls["seen_errors"][1])


async def test_compose_repairs_bad_json():
    gen, _ = _gen_sequence(["not json at all", json.dumps(GOOD_GRAPH)])
    res = await compose("make a demo", default_registry(), generator=gen)
    assert res.status == "ok"
    assert res.attempts == 2


async def test_compose_gives_up_after_max_attempts():
    gen, _ = _gen_sequence([json.dumps(BAD_GRAPH)])  # always invalid
    res = await compose("make a demo", default_registry(), generator=gen, max_attempts=3)
    assert res.status == "invalid"
    assert res.attempts == 3
    assert res.errors  # carries the last validation errors for the UI
    assert res.graph is not None  # best-effort graph returned for inspection
