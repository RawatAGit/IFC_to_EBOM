"""The report check that every scout hand-in must pass (moved from the v5 run driver, 2026-10-16)."""

from __future__ import annotations

from ifc_lca.engine import rules as engine
from ifc_lca.engine.contracts import Node, NodeReport


def scout_errors(ev, lk, rep: NodeReport, node: Node, node_members: set[str]) -> list[str]:
    errs = []
    if rep.node_id != node.node_id:
        errs.append(f"node_id must be {node.node_id}")
    ids = [r.rule_id for r in rep.rules]
    if len(ids) != len(set(ids)):
        errs.append("rule_id values must be unique")
    covered: set[str] = set()
    for r in rep.rules:
        if not r.rule_id.startswith(node.node_id + "_"):
            errs.append(f"{r.rule_id}: rule_id must start with '{node.node_id}_' (ids are shared across nodes)")
        rule_errs = engine.rule_errors(r, ev, lk)
        errs += rule_errs
        outside = engine.rule_reach_outside(ev, r, node_members)
        if outside:
            errs.append(f"{r.rule_id}: population includes {outside} members outside your node")
        if not rule_errs:
            covered |= set(engine.rule_population(ev, r, node_members))
    missing = node_members - covered
    if missing:
        errs.append(f"{len(missing)} of the {len(node_members)} members of your node are in no executable rule. "
                    "Every member needs a rule: a billing rule, or no_body=true with a reason.")
    return errs
