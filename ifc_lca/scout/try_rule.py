"""Prototype try_rule (2026-10-11): run a draft NodeReport through the real v5 engine.

The node is the whole class (node_id "N1"; rule ids start with "N1_").

usage: python -m ifc_lca.scout.try_rule BUILDING IfcClass REPORT.json
           [--full] [--out DIR]

REPORT.json is a NodeReport ({"node_id": "N1", "findings": "...", "rules": [...]}) or a bare
list of NodeRule objects. Prints: report errors (what the output validator would say),
facts about the executed rows, and the fixed hand-over codes per rule/row (what would go to a
person whatever a closer decides). Text readings (for_each=reading) call the DeepSeek reader;
without --full at most 12 distinct values are read. --out writes rules, rows, facts and
codes in full to DIR.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ifc_lca.scout.kit import load
from ifc_lca.engine import rules as engine, facts as facts_mod, handover
from ifc_lca.engine.contracts import Node, NodeReport, NodeRule
from ifc_lca.engine.report_check import scout_errors
from ifc_lca.engine.unit_policy import load_unit_policy

MAX_PRINT = 14000


def _short(obj, depth=0):
    """Clip lists to 8 items and strings to 300 chars, saying how many were left out."""
    if isinstance(obj, list):
        out = [_short(x, depth + 1) for x in obj[:8]]
        if len(obj) > 8:
            out.append(f"... {len(obj) - 8} more")
        return out
    if isinstance(obj, dict):
        items = list(obj.items())
        out = {str(k): _short(v, depth + 1) for k, v in items[:40]}
        if len(items) > 40:
            out["..."] = f"{len(items) - 40} more keys"
        return out
    if isinstance(obj, str) and len(obj) > 300:
        return obj[:300] + "...[clipped]"
    return obj


def evaluate(k, raw, *, reader_fn=None, store: dict | None = None, full: bool = False,
             out_dir: Path | None = None) -> dict:
    """Run a draft NodeReport (dict, or a bare list of rules) through the engine on a loaded kit.

    Returns the result dict (``schema_error`` instead when the report does not validate).
    ``reader_fn`` is only built on demand when None; ``store`` caches text readings across runs.
    """
    if isinstance(raw, list):
        raw = {"node_id": "N1", "findings": "", "rules": raw}
    try:
        rep = NodeReport.model_validate(raw)
    except ValueError as exc:
        return {"schema_error": str(exc)[:4000]}

    ev, lk = k.ev, k.lk
    members = set(ev.members)
    node = Node(node_id="N1", population_all_members=True, what_it_seems_to_be="the whole class",
                questions=[], look_first=[])
    errors = scout_errors(ev, lk, rep, node, members)
    runnable = [r for r in rep.rules if not engine.rule_errors(r, ev, lk)]

    if reader_fn is None and any(s.for_each == "reading" for r in runnable for s in r.rows):
        from ifc_lca.engine.agents import make_reader_fn

        reader_fn = make_reader_fn("v4", f"codeact_proto.{k.building}__{k.ifc_class}")
    store = {} if store is None else store

    ex = engine.execute(ev, lk, runnable, {r.rule_id: members for r in runnable}, reader_fn, store,
                        max_distinct_reads=None if full else 12)
    F = facts_mod.facts(ev, lk, ex, runnable, k.v5.multi_readings, facts_mod.calibration(ev))
    codes = handover.contract_codes(ev, lk, ex, load_unit_policy())

    by_row: dict[str, Counter] = defaultdict(Counter)
    clean = Counter()
    for i, r in enumerate(ex.rows):
        key = f"{r['rule_id']}/{r['row_id']}"
        cs = codes["rows"].get(i, [])
        for c in cs:
            by_row[key][c] += 1
        if r["status"] == "billed" and not cs:
            clean[key] += 1
    billed = Counter(f"{r['rule_id']}/{r['row_id']}" for r in ex.rows if r["status"] == "billed")
    totals: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for r in ex.rows:
        if r["status"] == "billed":
            totals[f"{r['rule_id']}/{r['row_id']}"][r["unit"]] += r["quantity"]

    out = {
        "n_members": len(members),
        "report_errors": errors,
        "engine_errors": ex.errors,
        "rows_per_rule_row": {k2: {"billed": billed[k2], "free_of_fixed_codes": clean[k2],
                                   "totals": dict(totals[k2]), "fixed_codes": dict(by_row[k2])}
                              for k2 in sorted(set(billed) | set(by_row))},
        "members_with_no_billed_row": Counter(c for cs in codes["members"].values() for c in cs),
        "excluded_members": len(ex.excluded),
        "facts": {k2: v for k2, v in F.items() if k2 != "structure"},
        "sample_billed": [r for r in ex.rows if r["status"] == "billed"][:3],
        "sample_unbilled": [r for r in ex.rows if r["status"] != "billed"][:3],
        "readings": "full" if full else "at most 12 distinct values read",
    }
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "rules.json").write_text(json.dumps([r.model_dump() for r in rep.rules], ensure_ascii=False, indent=1))
        (d / "report.json").write_text(json.dumps(rep.model_dump(), ensure_ascii=False, indent=1))
        with (d / "rows.jsonl").open("w", encoding="utf-8") as fh:
            for r in ex.rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        (d / "facts.json").write_text(json.dumps(F, ensure_ascii=False, indent=1, default=str))
        (d / "try_rule_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("building")
    ap.add_argument("ifc_class")
    ap.add_argument("report")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    raw = json.loads(Path(a.report).read_text(encoding="utf-8"))
    store: dict = {}
    readings_path = Path(a.out) / "readings.json" if a.out else None
    if readings_path and readings_path.exists():
        store = json.loads(readings_path.read_text(encoding="utf-8"))
    out = evaluate(load(a.building, a.ifc_class), raw, store=store, full=a.full,
                   out_dir=Path(a.out) if a.out else None)
    if "schema_error" in out:
        print(json.dumps(out, indent=1))
        return 1
    if readings_path:
        readings_path.write_text(json.dumps(store, ensure_ascii=False, default=str))
    text = json.dumps(_short(out), ensure_ascii=False, indent=1, default=str)
    if len(text) > MAX_PRINT:
        text = text[:MAX_PRINT] + "\n...[output clipped; use --out DIR for the full result]"
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
