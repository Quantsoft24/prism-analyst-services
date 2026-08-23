"""Throwaway stub components — prove the R1 pipeline end-to-end.

These exercise the full path: manifest -> registry -> graph JSON -> validate ->
compile -> run -> trace, with a real typed-port connection (Table -> Table -> Text).

They are intentionally trivial and pure (no I/O, no DB, no network) so the golden
test runs anywhere. **Delete this module at the start of R6**, when real finance
components arrive.
"""

from __future__ import annotations

from typing import Any

from .registry import ComponentRegistry
from .schema import ComponentSpec, Port, SettingField

# ---- stub_source: emits a list of N integers -------------------------------------
stub_source_spec = ComponentSpec(
    name="stub_source",
    kind="function",
    title="Stub Source",
    description="Emit a list of the integers 1..count (test fixture).",
    category="stub",
    outputs=[Port(name="items", type="Table")],
    settings=[SettingField(name="count", type="number", default=3)],
)


def _stub_source_run(node_input: Any, settings: dict[str, Any]) -> list[int]:
    count = int(settings.get("count", 3))
    return list(range(1, count + 1))


# ---- stub_transform: doubles each item -------------------------------------------
stub_transform_spec = ComponentSpec(
    name="stub_transform",
    kind="function",
    title="Stub Transform",
    description="Double every number in the incoming list (test fixture).",
    category="stub",
    inputs=[Port(name="in", type="Table")],
    outputs=[Port(name="out", type="Table")],
)


def _stub_transform_run(node_input: Any, settings: dict[str, Any]) -> list[int]:
    items = node_input or []
    return [x * 2 for x in items]


# ---- stub_sink: summarises the list ----------------------------------------------
stub_sink_spec = ComponentSpec(
    name="stub_sink",
    kind="function",
    title="Stub Sink",
    description="Summarise the incoming list to a text string (test fixture).",
    category="stub",
    inputs=[Port(name="in", type="Table")],
    outputs=[Port(name="result", type="Text")],
)


def _stub_sink_run(node_input: Any, settings: dict[str, Any]) -> str:
    items = node_input or []
    return f"sum={sum(items)} items={items}"


def register_stubs(registry: ComponentRegistry) -> None:
    """Register the three stub components into a registry."""
    registry.register(stub_source_spec, _stub_source_run)
    registry.register(stub_transform_spec, _stub_transform_run)
    registry.register(stub_sink_spec, _stub_sink_run)
