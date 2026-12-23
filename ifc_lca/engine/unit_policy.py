"""Unit policy : fixed units for the families the table lists,
free units for everything else. The table is data (ifc_lca/config/unit_policy.yaml);
this module only applies it. Conversion uses a linked reading of the SAME body in the
preferred unit; Python never invents a density."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "unit_policy.yaml"
UNITS = ("count", "m", "m2", "m3", "kg")


def load_unit_policy(path: Path | None = None) -> dict[str, dict[str, str]]:
    path = Path(path or os.environ.get("EI_UNIT_POLICY") or DEFAULT_PATH)
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    table = {}
    for family, entry in (raw.get("families") or {}).items():
        unit = (entry or {}).get("unit")
        if unit not in UNITS:
            raise ValueError(f"unit_policy: {family}: unit must be one of {UNITS}, got {unit!r}")
        table[str(family)] = {"unit": unit, "note": str((entry or {}).get("note") or "")}
    return table


def prompt_table(table: dict[str, dict[str, str]]) -> str:
    if not table:
        return "(no fixed units)"
    return "\n".join(f"- {f}: {e['unit']} ({e['note']})" for f, e in sorted(table.items()))


def apply_unit_policy(entry: dict[str, Any], table: dict[str, dict[str, str]]) -> None:
    """Hand-over row ``entry`` (unit, quantity, family, other_readings, flags) in place.

    Listed family + another unit: convert from body-level other readings in the
    preferred unit when they agree; else keep and flag ``unit_policy_not_met``."""
    policy = table.get(entry.get("material_family") or "")
    if policy is None or entry.get("quantity") is None:
        return
    want = policy["unit"]
    if entry["unit"] == want:
        return
    # a reading the scout marked comparable=false measures something else (e.g. the total
    # surface of a board, both faces): never a conversion source (seen on wall
    # boards converted m3 -> m2 from the total surface, ~2x)
    readings = [o for o in entry.get("other_readings") or []
                if o["unit"] == want and o.get("level", "body") == "body" and o.get("value")
                and o.get("comparable", True) is not False]
    values = [o["value"] for o in readings]
    if not values:
        entry["flags"].append(f"unit_policy_not_met:no_{want}_reading")
        return
    if any(not math.isclose(v, values[0], rel_tol=1e-6) for v in values):
        entry["flags"].append(f"unit_policy_not_met:{want}_readings_disagree")
        return
    entry["other_readings"].append(
        {"label": "bill as the scout wrote it", "unit": entry["unit"], "value": entry["quantity"], "level": "body"})
    entry["flags"].append(f"unit_converted_from:{entry['unit']}")
    entry.update(unit=want, quantity=values[0], unit_source=readings[0]["label"])
