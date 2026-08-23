"""The AI architect — turns a natural-language request into a validated workflow.

Design (per PRISM_STUDIO_ARCHITECTURE.md §6): the LLM is the *author*, not the
runtime. It emits a workflow graph as JSON, constrained to the real component
catalog; we run that through the **same validator** the canvas uses, and on failure
feed the errors back for a bounded **repair loop**. The result (valid or not) is
handed to the canvas for human review — the AI never runs anything.

The LLM call is injected as ``generator`` so the compose loop is deterministically
testable without a live model. The default generator uses the tiered model router.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field, ValidationError

from ..components.registry import ComponentRegistry
from ..engine.compile import _topo_order
from ..engine.graph import WorkflowGraph
from ..engine.validate import ValidationError as GraphError
from ..engine.validate import validate_graph

# A generator turns (prompt, catalog, prior_errors) into raw JSON text for a graph.
# Injected so tests can supply a deterministic fake instead of a live LLM.
Generator = Callable[[str, str, list[dict] | None], Awaitable[str]]

_MAX_ATTEMPTS = 3
_LAYOUT_X_STEP = 240
_LAYOUT_Y = 120


class ComposeResult(BaseModel):
    status: str  # "ok" | "invalid"
    graph: dict[str, Any] | None = None
    errors: list[GraphError] = Field(default_factory=list)
    attempts: int = 0
    message: str | None = None


def build_catalog(registry: ComponentRegistry) -> str:
    """A compact, LLM-readable description of the available components."""
    lines: list[str] = []
    for spec in registry.all():
        ins = ", ".join(f"{p.name}:{p.type}" for p in spec.inputs) or "—"
        outs = ", ".join(f"{p.name}:{p.type}" for p in spec.outputs) or "—"
        setts = (
            ", ".join(f"{s.name}:{s.type}" + (f"={s.default}" if s.default is not None else "") for s in spec.settings)
            or "—"
        )
        lines.append(
            f"- {spec.name} (v{spec.version}, {spec.kind}): {spec.description}\n"
            f"    inputs: [{ins}] | outputs: [{outs}] | settings: [{setts}]"
        )
    return "\n".join(lines)


_SYSTEM_TEMPLATE = """You are a workflow architect for PRISM Studio. Turn the user's \
request into a workflow graph using ONLY the components below. Do not invent components, \
ports, or settings.

AVAILABLE COMPONENTS:
{catalog}

RULES:
- Output ONLY a JSON object, no prose, matching exactly:
  {{"name": str, "nodes": [{{"id": str, "component": str, "settings": {{}}}}],
    "edges": [{{"from": str, "from_port": str, "to": str, "to_port": str}}]}}
- Node ids are unique short strings (e.g. "n1", "n2").
- Connect an output port to an input port ONLY when their types match.
- Every required input must be connected. Produce a single linear chain (no branches,
  no cycles): exactly one starting node, each node at most one incoming and one
  outgoing edge.
- Use component settings where the request implies them; otherwise omit them.
"""


async def _default_generator(prompt: str, catalog: str, prior_errors: list[dict] | None) -> str:
    """Real LLM generator via the tiered model router (JSON mode)."""
    from src.services.model_router import get_router

    system = _SYSTEM_TEMPLATE.format(catalog=catalog)
    user = prompt
    if prior_errors:
        user += (
            "\n\nYour previous attempt was INVALID. Fix these errors and return corrected JSON:\n"
            + json.dumps(prior_errors, ensure_ascii=False)
        )
    return await get_router().acomplete(
        "quality",
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,
        response_json=True,
    )


def _auto_layout(graph: WorkflowGraph) -> None:
    """Assign left-to-right positions (topological order) so the canvas renders cleanly."""
    order = _topo_order(graph)
    index = {nid: i for i, nid in enumerate(order)}
    for node in graph.nodes:
        node.position = {"x": float(80 + index.get(node.id, 0) * _LAYOUT_X_STEP), "y": float(_LAYOUT_Y)}


async def compose(
    prompt: str,
    registry: ComponentRegistry,
    *,
    generator: Generator | None = None,
    max_attempts: int = _MAX_ATTEMPTS,
) -> ComposeResult:
    """Generate -> validate -> repair (bounded). Returns the best graph + its status."""
    gen = generator or _default_generator
    catalog = build_catalog(registry)
    prior_errors: list[dict] | None = None
    last_graph_dump: dict[str, Any] | None = None
    last_errors: list[GraphError] = []

    for attempt in range(1, max_attempts + 1):
        raw = await gen(prompt, catalog, prior_errors)

        # Parse JSON defensively — a parse failure is just another repairable error.
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            last_errors = [GraphError(code="invalid_json", message="output was not valid JSON")]
            prior_errors = [e.model_dump() for e in last_errors]
            continue

        # Coerce to the graph model — pydantic errors are repairable too.
        try:
            graph = WorkflowGraph.model_validate(data)
        except ValidationError as ve:
            last_errors = [GraphError(code="schema_error", message=str(ve)[:500])]
            prior_errors = [e.model_dump() for e in last_errors]
            continue

        errors = validate_graph(graph, registry)
        if not errors:
            _auto_layout(graph)
            return ComposeResult(
                status="ok", graph=graph.model_dump(by_alias=True), errors=[], attempts=attempt
            )

        # Invalid — keep as best-effort and feed the errors back for repair.
        last_errors = errors
        last_graph_dump = graph.model_dump(by_alias=True)
        prior_errors = [e.model_dump() for e in errors]

    return ComposeResult(
        status="invalid",
        graph=last_graph_dump,
        errors=last_errors,
        attempts=max_attempts,
        message="Could not produce a valid workflow after repair attempts.",
    )
