"""High-level Studio orchestration: validate then run a workflow graph.

This is the seam the R1 REST router and (later) the canvas/AI composer call. R1 keeps
it in-process and DB-free; persistence (studio_workflows / _versions / _runs) layers
on top without changing this contract.
"""

from __future__ import annotations

from typing import Any

from .components.registry import ComponentRegistry
from .components._stub import register_stubs
from .engine.graph import WorkflowGraph
from .engine.run import run_workflow
from .engine.validate import validate_graph


def default_registry() -> ComponentRegistry:
    """A registry preloaded with the R1 stub components.

    R6 replaces this with real components loaded from the catalog + integration
    adapters. For now it is the single place the stubs are wired in.
    """
    registry = ComponentRegistry()
    register_stubs(registry)
    return registry


async def validate_and_run(
    graph_dict: dict[str, Any],
    registry: ComponentRegistry,
    initial_input: Any = None,
    pins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse -> validate -> (if valid) run. Returns a JSON-serialisable result.

    ``pins`` maps node id -> a mocked output (that node returns it without executing).
    """
    graph = WorkflowGraph.model_validate(graph_dict)
    errors = validate_graph(graph, registry)
    if errors:
        return {"status": "invalid", "errors": [e.model_dump() for e in errors]}
    result = await run_workflow(graph, registry, initial_input=initial_input, pins=pins)
    return {
        "status": result.status,
        "result": result.result,
        "node_trace": [t.model_dump() for t in result.node_trace],
        "error": result.error,
    }
