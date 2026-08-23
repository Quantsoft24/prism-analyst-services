"""R1 skeleton tests — component registry, validator, compiler, and the golden
end-to-end run. All DB-free and network-free (the stub components are pure), so
these run anywhere, including CI without Postgres.
"""

from __future__ import annotations

import pytest

from src.studio.components._stub import register_stubs
from src.studio.components.registry import ComponentRegistry
from src.studio.engine.graph import WorkflowGraph
from src.studio.engine.run import run_workflow
from src.studio.engine.validate import validate_graph
from src.studio.service import default_registry, validate_and_run


@pytest.fixture
def registry() -> ComponentRegistry:
    reg = ComponentRegistry()
    register_stubs(reg)
    return reg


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


# ---- registry --------------------------------------------------------------------
def test_registry_registers_and_resolves(registry: ComponentRegistry):
    assert registry.has("stub_source")
    assert registry.get("stub_transform").outputs[0].type == "Table"
    assert callable(registry.runner("stub_sink"))
    assert len(registry.catalog()) == 3


def test_registry_rejects_duplicate():
    reg = ComponentRegistry()
    register_stubs(reg)
    with pytest.raises(ValueError):
        register_stubs(reg)  # second registration collides


# ---- validator -------------------------------------------------------------------
def test_validate_accepts_valid_linear_graph(registry: ComponentRegistry):
    graph = WorkflowGraph.model_validate(LINEAR_GRAPH)
    assert validate_graph(graph, registry) == []


def test_validate_rejects_unknown_component(registry: ComponentRegistry):
    g = WorkflowGraph.model_validate(
        {"name": "x", "nodes": [{"id": "n1", "component": "nope"}], "edges": []}
    )
    codes = {e.code for e in validate_graph(g, registry)}
    assert "unknown_component" in codes


def test_validate_rejects_type_mismatch(registry: ComponentRegistry):
    # stub_sink.result (Text) -> stub_transform.in (Table) is a real type mismatch
    g = WorkflowGraph.model_validate(
        {
            "name": "x",
            "nodes": [
                {"id": "a", "component": "stub_sink"},
                {"id": "b", "component": "stub_transform"},
            ],
            "edges": [{"from": "a", "from_port": "result", "to": "b", "to_port": "in"}],
        }
    )
    codes = {e.code for e in validate_graph(g, registry)}
    assert "type_mismatch" in codes


def test_validate_rejects_unknown_port(registry: ComponentRegistry):
    g = WorkflowGraph.model_validate(
        {
            "name": "x",
            "nodes": [
                {"id": "n1", "component": "stub_source"},
                {"id": "n2", "component": "stub_sink"},
            ],
            "edges": [{"from": "n1", "from_port": "WRONG", "to": "n2", "to_port": "in"}],
        }
    )
    codes = {e.code for e in validate_graph(g, registry)}
    assert "unknown_output_port" in codes


def test_validate_rejects_dangling_required_input(registry: ComponentRegistry):
    # stub_transform has a required input 'in' that is left unconnected
    g = WorkflowGraph.model_validate(
        {"name": "x", "nodes": [{"id": "n2", "component": "stub_transform"}], "edges": []}
    )
    codes = {e.code for e in validate_graph(g, registry)}
    assert "dangling_required_input" in codes


def test_validate_rejects_cycle(registry: ComponentRegistry):
    g = WorkflowGraph.model_validate(
        {
            "name": "x",
            "nodes": [
                {"id": "a", "component": "stub_transform"},
                {"id": "b", "component": "stub_transform"},
            ],
            "edges": [
                {"from": "a", "from_port": "out", "to": "b", "to_port": "in"},
                {"from": "b", "from_port": "out", "to": "a", "to_port": "in"},
            ],
        }
    )
    codes = {e.code for e in validate_graph(g, registry)}
    # a cycle also removes any entry node
    assert "cycle" in codes or "no_entry" in codes


def test_validate_rejects_fan_in(registry: ComponentRegistry):
    g = WorkflowGraph.model_validate(
        {
            "name": "x",
            "nodes": [
                {"id": "s1", "component": "stub_source"},
                {"id": "s2", "component": "stub_source"},
                {"id": "sink", "component": "stub_sink"},
            ],
            "edges": [
                {"from": "s1", "from_port": "items", "to": "sink", "to_port": "in"},
                {"from": "s2", "from_port": "items", "to": "sink", "to_port": "in"},
            ],
        }
    )
    codes = {e.code for e in validate_graph(g, registry)}
    assert "fan_in_unsupported" in codes


# ---- golden end-to-end -----------------------------------------------------------
async def test_compile_and_run_golden(registry: ComponentRegistry):
    graph = WorkflowGraph.model_validate(LINEAR_GRAPH)
    assert validate_graph(graph, registry) == []
    result = await run_workflow(graph, registry)
    assert result.status == "success", result.error
    assert result.result == "sum=12 items=[2, 4, 6]"
    assert [t.node for t in result.node_trace] == ["n1", "n2", "n3"]
    assert result.node_trace[0].output == [1, 2, 3]
    assert result.node_trace[1].output == [2, 4, 6]


async def test_service_validate_and_run_happy_path():
    out = await validate_and_run(LINEAR_GRAPH, default_registry())
    assert out["status"] == "success"
    assert out["result"] == "sum=12 items=[2, 4, 6]"
    assert len(out["node_trace"]) == 3


async def test_service_reports_invalid_graph():
    bad = {"name": "x", "nodes": [{"id": "n1", "component": "nope"}], "edges": []}
    out = await validate_and_run(bad, default_registry())
    assert out["status"] == "invalid"
    assert any(e["code"] == "unknown_component" for e in out["errors"])


async def test_run_with_pinned_node_mocks_its_output(registry: ComponentRegistry):
    """R4 mock/pin: a pinned node returns its value without executing; downstream
    consumes it (so upstream/this step can be iterated without re-running)."""
    graph = WorkflowGraph.model_validate(LINEAR_GRAPH)
    result = await run_workflow(graph, registry, pins={"n2": [100]})
    assert result.status == "success", result.error
    trace = {t.node: t.output for t in result.node_trace}
    assert trace["n1"] == [1, 2, 3]  # upstream still runs
    assert trace["n2"] == [100]  # pinned value, transform NOT executed (would be [2,4,6])
    assert result.result == "sum=100 items=[100]"  # downstream consumed the pin
