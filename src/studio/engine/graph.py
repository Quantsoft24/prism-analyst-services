"""The Workflow graph model — a workflow saved as data (nodes + edges).

This is the normalised, server-side form. The R2 canvas (React Flow) will map to it.
Because a workflow is just data, the same shape is produced by the AI composer (R3)
or a human on the canvas, and is validated / compiled / run identically either way.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GraphNode(BaseModel):
    """One box on the canvas — an instance of a component with its settings.

    ``position`` is UI-only layout ({x, y} on the canvas). It is persisted with the
    graph so a saved workflow reopens with the same layout; the validator and
    compiler ignore it.
    """

    id: str
    component: str
    component_version: int = 1
    settings: dict[str, Any] = Field(default_factory=dict)
    position: dict[str, float] | None = None


class GraphEdge(BaseModel):
    """One arrow — connects an output port of one node to an input port of another."""

    model_config = ConfigDict(populate_by_name=True)

    from_: str = Field(alias="from")
    from_port: str
    to: str
    to_port: str


class WorkflowGraph(BaseModel):
    """A complete, saveable workflow."""

    name: str
    version: int = 1
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    def node(self, node_id: str) -> GraphNode | None:
        return next((n for n in self.nodes if n.id == node_id), None)
