"""The Runner — execute a compiled workflow and collect a per-node trace.

R1 runs synchronously (well, via a private event loop) against an in-memory session
service — simplest thing that works. R5 moves execution behind the DB-poll worker
(`src/portfolio/worker.py`) with a persistent SessionService + resumability for
durable / real-time workflows.

Data flow and the run harness are verified against ADK 2.7.1 (see the R1 spike): each
node's return value is forwarded to the next node as ``node_input`` via
``Event.output`` — no session-state writes needed — and ``Event.node_info.name``
identifies the emitting node for the trace.
"""

from __future__ import annotations

import uuid
from typing import Any

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from ..components.registry import ComponentRegistry
from .compile import compile_graph
from .graph import WorkflowGraph

_APP_NAME = "studio"


class NodeTrace(BaseModel):
    node: str
    output: Any = None


class RunResult(BaseModel):
    status: str  # "success" | "error"
    result: Any = None
    node_trace: list[NodeTrace] = Field(default_factory=list)
    error: str | None = None


def _jsonable(value: Any) -> Any:
    """Best-effort convert a node output to something JSON-serialisable for the trace."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return repr(value)


async def run_workflow(
    graph: WorkflowGraph,
    registry: ComponentRegistry,
    initial_input: Any = None,
    pins: dict[str, Any] | None = None,
) -> RunResult:
    """Compile and execute a validated workflow graph. Never raises — errors are
    captured into ``RunResult.error`` (this is orchestration, not a tool node).

    ``pins`` maps node id -> a mocked output value (that node returns it without
    executing) — used for per-node debugging / iterating downstream steps.
    """
    try:
        workflow = compile_graph(graph, registry, pins=pins)
        session_service = InMemorySessionService()
        user_id = "system"
        session_id = uuid.uuid4().hex
        await session_service.create_session(
            app_name=_APP_NAME, user_id=user_id, session_id=session_id
        )
        runner = Runner(app_name=_APP_NAME, node=workflow, session_service=session_service)

        message = types.Content(
            role="user", parts=[types.Part(text=str(initial_input or ""))]
        )
        trace: list[NodeTrace] = []
        final: Any = None
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=message
        ):
            node_info = getattr(event, "node_info", None)
            node_name = getattr(node_info, "name", None) if node_info else None
            output = getattr(event, "output", None)
            if node_name is not None and output is not None:
                trace.append(NodeTrace(node=node_name, output=_jsonable(output)))
                final = output
        return RunResult(status="success", result=_jsonable(final), node_trace=trace)
    except Exception as exc:  # noqa: BLE001 — orchestration boundary, not a tool
        return RunResult(status="error", error=f"{type(exc).__name__}: {exc}")
