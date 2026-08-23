"""The Compiler — turns a saved workflow graph (JSON) into an ADK 2.x ``Workflow``.

Verified against ADK 2.7.1 (see PRISM_ADK2_MIGRATION.md and the R1 spike):
- Each component becomes a ``FunctionNode`` whose function is a closure that binds
  the node's settings at compile time and takes ``node_input`` (the upstream node's
  output) at run time.
- ``FunctionNode`` default binding is ``state`` mode, in which a parameter literally
  named ``node_input`` receives the whole upstream output (ADK
  ``_function_node._bind_parameters``). That is exactly the closure signature below.
- Nodes are chained with a single sequential edge tuple ``("START", n1, n2, ...)``.

R1 handles linear chains only (the validator enforces this). Branching / routes /
fan-in (JoinNode) arrive with R5.
"""

from __future__ import annotations

from typing import Any, Callable

from google.adk import Workflow
from google.adk.workflow import FunctionNode

from ..components.registry import ComponentRegistry
from .graph import WorkflowGraph


def _topo_order(graph: WorkflowGraph) -> list[str]:
    """Return node ids in execution order (Kahn's algorithm). Assumes a valid DAG."""
    ids = [n.id for n in graph.nodes]
    indeg = {i: 0 for i in ids}
    for e in graph.edges:
        if e.to in indeg:
            indeg[e.to] += 1
    # preserve declared order among ready nodes for deterministic output
    ready = [i for i in ids if indeg[i] == 0]
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for e in graph.edges:
            if e.from_ == cur and e.to in indeg:
                indeg[e.to] -= 1
                if indeg[e.to] == 0:
                    ready.append(e.to)
    return order


# Sentinel: this node is not pinned (distinct from a legitimate pinned value of None).
_UNSET = object()


def _make_node_fn(
    runner: Callable[[Any, dict], Any], settings: dict, pinned: Any = _UNSET
) -> Callable[..., Any]:
    """Build the per-node closure: settings baked in, ``node_input`` carries dataflow.

    If ``pinned`` is set, the node is a mock — it returns the pinned value without
    executing the component (n8n-style pinData), so downstream nodes can be iterated
    without re-running this step.
    """

    def _fn(node_input: Any = None) -> Any:
        if pinned is not _UNSET:
            return pinned
        return runner(node_input, settings)

    return _fn


def compile_graph(
    graph: WorkflowGraph,
    registry: ComponentRegistry,
    pins: dict[str, Any] | None = None,
) -> Workflow:
    """Compile a validated linear workflow graph into an ADK ``Workflow``.

    Precondition: ``graph`` has passed ``validate_graph`` (linear, DAG, known
    components). Raises ``KeyError`` if a component/runner is missing.

    ``pins`` maps node id -> a mocked output value; a pinned node returns that value
    instead of executing (for debugging / iterating downstream steps).
    """
    pins = pins or {}
    fn_nodes: dict[str, FunctionNode] = {}
    for gn in graph.nodes:
        spec = registry.get(gn.component, gn.component_version)
        runner = registry.runner(gn.component, gn.component_version)
        if spec is None or runner is None:
            raise KeyError(f"component not registered: {gn.component} v{gn.component_version}")
        # merge declared setting defaults with the node's overrides
        settings = {s.name: s.default for s in spec.settings if s.default is not None}
        settings.update(gn.settings)
        pinned = pins[gn.id] if gn.id in pins else _UNSET
        fn_nodes[gn.id] = FunctionNode(func=_make_node_fn(runner, settings, pinned), name=gn.id)

    order = _topo_order(graph)
    chain: list[Any] = ["START"] + [fn_nodes[i] for i in order]
    return Workflow(name=graph.name, edges=[tuple(chain)])
