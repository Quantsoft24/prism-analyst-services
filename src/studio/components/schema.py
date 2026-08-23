"""The Component contract (manifest).

A Component is a reusable black-box capability. Its *manifest* (this module) is the
single source of truth that drives three consumers (per PRISM_STUDIO_ARCHITECTURE.md
section 3.2): the UI settings form (R2), connection type-checking (the validator),
and the AI component catalog (R3).

The manifest is **pure, JSON-serialisable data** — the runtime callable that actually
executes the component is held separately by the registry, so a manifest can be
shipped to the frontend / fed to an LLM without dragging code along.

This extends the spirit of the existing declarative integration registry
(`src/integrations/schema.py` :: IntegrationSpec) with typed input/output ports.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# The closed finance type-set for ports. Two ports may connect only if their types
# match (with ``Any`` acting as a wildcard). Extend this set deliberately — a small
# closed vocabulary is what keeps connection-checking (and the AI composer) reliable.
PortType = Literal[
    "Any",
    "Text",
    "Table",
    "Instrument",
    "Instrument[]",
    "NewsItem[]",
    "Filing[]",
    "TimeSeries",
    "Signal",
    "Alert",
]

ComponentKind = Literal["function", "ai", "service", "mcp", "a2a", "subworkflow"]

SettingType = Literal[
    "string", "number", "boolean", "enum", "multiselect", "duration", "secret_ref"
]


class Port(BaseModel):
    """A typed input or output socket on a component."""

    name: str
    type: PortType = "Any"
    required: bool = True
    description: str = ""


class SettingField(BaseModel):
    """A user-configurable setting. Drives the auto-generated UI form (R2).

    ``secret_ref`` settings hold a *reference* (an env-var / vault key name), never a
    raw secret value — resolved at run time and redacted from traces.
    """

    name: str
    type: SettingType = "string"
    default: Any = None
    options: list[str] = Field(default_factory=list)  # for enum / multiselect
    required: bool = False
    description: str = ""


class ComponentSpec(BaseModel):
    """A component manifest — pure data (no callable lives here)."""

    name: str
    version: int = 1  # bump on a breaking change; saved workflows pin a version
    kind: ComponentKind = "function"
    title: str = ""
    description: str = ""  # also fed to the AI catalog (R3)
    category: str = "misc"
    inputs: list[Port] = Field(default_factory=list)
    outputs: list[Port] = Field(default_factory=list)
    settings: list[SettingField] = Field(default_factory=list)
    # governance
    firm_scoped: bool = True
    required_secrets: list[str] = Field(default_factory=list)

    # ---- convenience lookups -------------------------------------------------
    @property
    def key(self) -> tuple[str, int]:
        return (self.name, self.version)

    def output_port(self, name: str) -> Port | None:
        return next((p for p in self.outputs if p.name == name), None)

    def input_port(self, name: str) -> Port | None:
        return next((p for p in self.inputs if p.name == name), None)

    def setting(self, name: str) -> SettingField | None:
        return next((s for s in self.settings if s.name == name), None)
