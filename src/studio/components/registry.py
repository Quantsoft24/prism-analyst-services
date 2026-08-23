"""The Component registry.

Holds each component's manifest (pure data) alongside its runtime callable. Keeping
the callable here (not on the manifest) means manifests stay JSON-serialisable for
the UI form / AI catalog, while the engine can still resolve an executable.

Design decision (R1): this is a thin, standalone registry — it does **not** modify
the live integration registry (`src/integrations/registry.py`). When R6 adds
``service`` / ``mcp`` / ``a2a`` components, this registry will *delegate* to the
existing integration adapters (compose, don't fork). For R1 only ``function``
components (the stubs) are registered.
"""

from __future__ import annotations

from typing import Any, Callable

from .schema import ComponentSpec

# A component's runtime contract: given the upstream node's output (``node_input``,
# ``None`` for an entry node) and the node's resolved settings, return this node's
# output. Kept deliberately simple for R1 (single input); fan-in arrives with R5.
ComponentRunner = Callable[[Any, dict[str, Any]], Any]


class ComponentRegistry:
    """In-memory registry of components, keyed by ``(name, version)``."""

    def __init__(self) -> None:
        self._specs: dict[tuple[str, int], ComponentSpec] = {}
        self._runners: dict[tuple[str, int], ComponentRunner] = {}

    def register(self, spec: ComponentSpec, run: ComponentRunner) -> None:
        if spec.key in self._specs:
            raise ValueError(f"component already registered: {spec.name} v{spec.version}")
        self._specs[spec.key] = spec
        self._runners[spec.key] = run

    def has(self, name: str, version: int = 1) -> bool:
        return (name, version) in self._specs

    def get(self, name: str, version: int = 1) -> ComponentSpec | None:
        return self._specs.get((name, version))

    def runner(self, name: str, version: int = 1) -> ComponentRunner | None:
        return self._runners.get((name, version))

    def all(self) -> list[ComponentSpec]:
        return list(self._specs.values())

    def catalog(self) -> list[dict[str, Any]]:
        """Manifests as plain dicts — for the UI (R2) and the AI composer (R3)."""
        return [s.model_dump() for s in self._specs.values()]
