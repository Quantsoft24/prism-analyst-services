"""The Validator — runs before save and before run.

Rejects malformed graphs so neither a human nor (later) the AI composer can build
something that would fail at run time. The structured error list is reused verbatim
by the R3 AI validate->repair loop.

R1 scope: linear chains only (each node has at most one incoming and one outgoing
edge). Branching / conditional routes / fan-in (JoinNode) arrive with R5 — until
then the validator rejects them explicitly rather than silently mis-running them.
"""

from __future__ import annotations

from pydantic import BaseModel

from ..components.registry import ComponentRegistry
from .graph import WorkflowGraph


class ValidationError(BaseModel):
    code: str
    message: str
    node: str | None = None


def _types_compatible(out_type: str, in_type: str) -> bool:
    return out_type == in_type or out_type == "Any" or in_type == "Any"


def validate_graph(graph: WorkflowGraph, registry: ComponentRegistry) -> list[ValidationError]:
    errors: list[ValidationError] = []

    # 0. unique node ids
    ids = [n.id for n in graph.nodes]
    dupes = {i for i in ids if ids.count(i) > 1}
    for d in sorted(dupes):
        errors.append(ValidationError(code="duplicate_node_id", node=d, message=f"duplicate node id '{d}'"))
    if not graph.nodes:
        errors.append(ValidationError(code="empty_graph", message="workflow has no nodes"))
        return errors

    id_set = set(ids)

    # 1. components exist at the pinned version + 2. settings valid
    for n in graph.nodes:
        spec = registry.get(n.component, n.component_version)
        if spec is None:
            errors.append(ValidationError(
                code="unknown_component", node=n.id,
                message=f"component '{n.component}' v{n.component_version} is not registered",
            ))
            continue
        for sf in spec.settings:
            if sf.required and sf.name not in n.settings and sf.default is None:
                errors.append(ValidationError(
                    code="missing_required_setting", node=n.id,
                    message=f"required setting '{sf.name}' is missing",
                ))
            if sf.type in ("enum", "multiselect") and sf.name in n.settings:
                val = n.settings[sf.name]
                vals = val if isinstance(val, list) else [val]
                bad = [v for v in vals if v not in sf.options]
                if bad:
                    errors.append(ValidationError(
                        code="invalid_setting_option", node=n.id,
                        message=f"setting '{sf.name}' has invalid option(s) {bad}; allowed: {sf.options}",
                    ))

    # 3. edge endpoints exist (nodes + ports) + 4. port types match
    indeg: dict[str, int] = {i: 0 for i in id_set}
    outdeg: dict[str, int] = {i: 0 for i in id_set}
    for e in graph.edges:
        if e.from_ not in id_set:
            errors.append(ValidationError(code="unknown_edge_source", message=f"edge from unknown node '{e.from_}'"))
            continue
        if e.to not in id_set:
            errors.append(ValidationError(code="unknown_edge_target", message=f"edge to unknown node '{e.to}'"))
            continue
        outdeg[e.from_] += 1
        indeg[e.to] += 1
        src_spec = registry.get(graph.node(e.from_).component, graph.node(e.from_).component_version)
        dst_spec = registry.get(graph.node(e.to).component, graph.node(e.to).component_version)
        if src_spec is None or dst_spec is None:
            continue  # already reported as unknown_component
        op = src_spec.output_port(e.from_port)
        ip = dst_spec.input_port(e.to_port)
        if op is None:
            errors.append(ValidationError(code="unknown_output_port", node=e.from_,
                message=f"node '{e.from_}' has no output port '{e.from_port}'"))
        if ip is None:
            errors.append(ValidationError(code="unknown_input_port", node=e.to,
                message=f"node '{e.to}' has no input port '{e.to_port}'"))
        if op is not None and ip is not None and not _types_compatible(op.type, ip.type):
            errors.append(ValidationError(code="type_mismatch", node=e.to,
                message=f"port type mismatch: {e.from_}.{e.from_port} ({op.type}) -> "
                        f"{e.to}.{e.to_port} ({ip.type})"))

    # 5. required input ports are connected
    connected_inputs: set[tuple[str, str]] = {(e.to, e.to_port) for e in graph.edges}
    for n in graph.nodes:
        spec = registry.get(n.component, n.component_version)
        if spec is None:
            continue
        for p in spec.inputs:
            if p.required and (n.id, p.name) not in connected_inputs:
                errors.append(ValidationError(code="dangling_required_input", node=n.id,
                    message=f"required input '{n.id}.{p.name}' is not connected"))

    # 6. R1 linearity: no fan-in / fan-out (deferred to R5)
    for i in id_set:
        if indeg.get(i, 0) > 1:
            errors.append(ValidationError(code="fan_in_unsupported", node=i,
                message=f"node '{i}' has multiple incoming edges (fan-in / JoinNode is R5)"))
        if outdeg.get(i, 0) > 1:
            errors.append(ValidationError(code="fan_out_unsupported", node=i,
                message=f"node '{i}' has multiple outgoing edges (branching is R5)"))

    # 7. exactly one entry node (no incoming edges)
    entries = [i for i in id_set if indeg.get(i, 0) == 0]
    if len(entries) == 0:
        errors.append(ValidationError(code="no_entry", message="no entry node (every node has an incoming edge — cycle?)"))
    elif len(entries) > 1:
        errors.append(ValidationError(code="multiple_entries",
            message=f"multiple entry nodes {sorted(entries)} (R1 supports a single linear chain)"))

    # 8. no cycles (Kahn's algorithm over the current in-degrees)
    remaining = dict(indeg)
    queue = [i for i in id_set if remaining[i] == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for e in graph.edges:
            if e.from_ == cur and e.to in remaining:
                remaining[e.to] -= 1
                if remaining[e.to] == 0:
                    queue.append(e.to)
    if visited < len(id_set):
        errors.append(ValidationError(code="cycle", message="workflow graph contains a cycle (loops are R5)"))

    return errors
