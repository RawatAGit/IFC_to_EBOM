"""Class stage check and building join of the MEP takeoff harness (2026-10-18).

check()  one class job's table: every element of the class exactly once, outcome bill / exclude / review, a billed
         row on a fillable template block with a designation, unit m or kpl and a positive quantity, a rule on every
         row that is not billed. A billed block differs from the location stage's block only with a block_reason
         (the row remains billed and goes to review). Optional derived lines (items the model does not contain but a
         stated convention needs) carry the convention and how they were counted.
join()   all class jobs of one run: the building's lines (measured, billed after the project's stick rounding), the
         review list, and the filled workbooks (one per discipline). The block of a billed element (2026-10-21,
         final_blocks): the class agent's, or the current location step's where the class worked from an earlier
         one; a covering billed on another block than the element it covers goes to review (2026-10-22: the location
         step decides with the rule block 'covered_element'). Cross-class facts for review (and for the
         reconcile round): scope rules applied in one class only, lines billed from more than one source, names
         that are not in the catalogue (2026-10-23: check() makes the agent pick a catalogue name or answer why
         none fits; LLMs read and interpret, the names come from the catalogue). An item derived by more than one
         class is billed once, from the class the pack names for it (2026-10-24, derived_once; check() refuses a
         derived item another class bills). Every derived line is a prediction: one review item per class and
         convention (2026-11-04, predicted_items), and the workbook marks the line.
Rules in force (2026-11-06, for models that apply a rule differently from pass to pass): every row names its rule. The
agent declares how each exclude rule shows in this model (check's ``scope``); Python only holds it to its own declaration,
in its class (scope_check) and, at submit, in the other classes (peer_scope_problems). A covering's name that takes its
host's size must carry the size of the host's billed line (host_size_check). Where a check cannot run the elements are
listed for review, and every rule with what it removed is listed in not_billed.csv and the workbooks.
Python checks, adds up and rounds as the project states; it decides nothing.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ifc_lca.mep.project import Project, norm

OUTCOMES = ("bill", "exclude", "review")
# IFC schema classes of discrete pieces (fittings, valves, terminals, devices): bought by the piece, never by the metre,
# unless the catalogue itself has a metre family for the name (2026-12-01). IFC4 occurrence classes, then the IFC2x3
# generic flow classes the same pieces arrive as in older models.
DISCRETE_PIECE_CLASSES = {
    "IfcValve", "IfcAirTerminal", "IfcSpaceHeater", "IfcSanitaryTerminal", "IfcWasteTerminal",
    "IfcDamper", "IfcDuctSilencer", "IfcFan", "IfcFilter", "IfcFlowMeter", "IfcCoil",
    "IfcDuctFitting", "IfcPipeFitting",
    "IfcPump", "IfcHeatExchanger", "IfcTank", "IfcBoiler", "IfcChiller",
    "IfcUnitaryEquipment", "IfcAirToAirHeatRecovery", "IfcFireSuppressionTerminal",
    "IfcFlowInstrument", "IfcSensor", "IfcActuator",
    "IfcFlowFitting", "IfcFlowController", "IfcFlowMovingDevice", "IfcEnergyConversionDevice",
    "IfcFlowStorageDevice", "IfcFlowTreatmentDevice", "IfcFlowTerminal",
}
COLS = ["token", "outcome", "block", "designation", "unit", "qty", "rule"]
OPTIONAL = ["block_reason", "note"]
DCOLS = ["block", "designation", "unit", "qty", "convention", "basis"]
REVIEW = "review"


def _frame(x) -> pd.DataFrame:
    """A DataFrame (token as a column or as the index) or a list of row dicts."""
    d = pd.DataFrame(x).copy()
    if "token" not in d.columns and d.index.name == "token":
        d = d.reset_index()
    return d


GEOM_LENGTH_COLS = ("geom:length_m", "geom:centreline_m", "geom:area_length_m")


def _positive_finite_row(frame: pd.DataFrame | None, token: str) -> list[float]:
    if frame is None or not len(frame.columns) or token not in frame.index:
        return []
    vals = pd.to_numeric(frame.loc[token], errors="coerce").to_numpy(dtype=float).ravel()
    return vals[(vals > 0) & np.isfinite(vals)].tolist()


def prerounded(project: Project, df: pd.DataFrame, features: pd.DataFrame | None = None,
               raw_lengths: pd.DataFrame | None = None,
               unit_factor: float = 1.0) -> list[tuple[str, str, float, float, float]]:
    """Billed metre rows whose quantity equals ceil(measured / stick) * stick while differing from the element's
    measured length readings: join applies stick rounding afterwards, so class agents must report measured metres.
    Returns [(token, designation, qty, measured_m, stick_m)]."""
    b = df[(df["outcome"] == "bill") & (df["unit"] == "m") & (df["qty"] > 0) & np.isfinite(df["qty"])]
    if b.empty:
        return []
    if not (project.cfg.get("rounding_rules") or project.rounding.get("rules")
            or float(project.rounding.get("stick_m") or 0) > 0):
        return []
    gcols = [c for c in GEOM_LENGTH_COLS if features is not None and c in features.columns]
    if not gcols and (raw_lengths is None or raw_lengths.empty):
        return []
    G = features[gcols].apply(pd.to_numeric, errors="coerce") if gcols else None
    R = (raw_lengths.apply(pd.to_numeric, errors="coerce") * unit_factor
         if (raw_lengths is not None and not raw_lengths.empty) else None)
    stick_of = _stick_lookup(project)
    hits = []
    for row in b.itertuples():
        s = stick_of(str(row.designation))
        if s <= 0:
            continue
        q = float(row.qty)
        k = round(q / s)
        if k < 1 or abs(q - k * s) > 1e-4 * max(1.0, q):
            continue
        gv = _positive_finite_row(G, row.token)
        rv = _positive_finite_row(R, row.token)
        allv = gv + rv
        if not allv or any(abs(v - q) <= max(0.01, 0.01 * v) for v in allv):
            continue
        cand = gv if gv else rv
        matched = [v for v in cand
                   if v < q - max(0.01, 0.01 * v) and abs(math.ceil(v / s - 1e-9) * s - q) <= 1e-4 * max(1.0, q)]
        if matched:
            hits.append((row.token, str(row.designation), q, max(matched), s))
    return hits


def unconverted(df: pd.DataFrame, raw_lengths: pd.DataFrame | None, unit_factor: float) -> dict:
    """Billed metre rows whose quantity equals the raw value of one of the element's length measures while the
    project length unit is not the metre: the value was not converted. ``raw_lengths``: token x length-measure
    feature, numbers in project units. Returns {feature: rows}."""
    if raw_lengths is None or raw_lengths.empty or abs(unit_factor - 1.0) < 1e-12:
        return {}
    b = df[(df["outcome"] == "bill") & (df["unit"] == "m") & (df["qty"] > 0)].set_index("token")["qty"]
    r = raw_lengths.reindex(b.index)
    hits = {}
    for f in r.columns:
        x = pd.to_numeric(r[f], errors="coerce")
        n = int(((x - b).abs() <= 1e-6 * x.abs().clip(lower=1.0)).sum())
        if n:
            hits[f] = n
    return hits


def check(project: Project, location: pd.DataFrame, members: list[str], table, derived=None,
          out_dir: Path | None = None, raw_lengths: pd.DataFrame | None = None, unit_factor: float = 1.0,
          off_catalogue: dict | None = None, ifc_class: str | None = None, features: pd.DataFrame | None = None,
          scope: dict | None = None) -> dict:
    """``location``: token -> block (the location stage's final location.csv). ``members``: the class's tokens.
    ``raw_lengths`` / ``unit_factor``: the class's length-measure values in project units and the unit's factor to
    the metre (to catch unconverted lengths). ``off_catalogue``: {designation: {family, evidence}} for billed names
    that are not in the catalogue (catalogue_check). ``ifc_class``: the class of the job; a derived line of an item
    the pack bills from another class (Project.billing_classes) is a problem (2026-10-24). ``features``: the class's
    rows of the facts table, ``scope``: the agent's declaration per exclude rule (scope_check); no features, no check."""
    problems, notes = [], []
    df = _frame(table)
    miss = [c for c in COLS if c not in df.columns]
    if miss:
        return {"ok": False, "problems": [f"the table lacks columns {miss} (needs {COLS}, optional {OPTIONAL})"]}
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = ""
    for c in COLS + OPTIONAL:
        if c != "qty":
            df[c] = df[c].fillna("").astype(str)
    df["qty"] = pd.to_numeric(df["qty"].replace("", math.nan), errors="coerce")
    universe = set(members)
    dup = df["token"][df["token"].duplicated()].unique()
    if len(dup):
        problems.append(f"{len(dup)} tokens listed more than once, e.g. {list(dup[:3])}")
    missing, foreign = universe - set(df["token"]), set(df["token"]) - universe
    if missing:
        problems.append(f"{len(missing)} elements of the class missing, e.g. {sorted(missing)[:3]}")
    if foreign:
        problems.append(f"{len(foreign)} tokens are not elements of the class, e.g. {sorted(foreign)[:3]}")
    bad = df[~df["outcome"].isin(OUTCOMES)]
    if len(bad):
        problems.append(f"{len(bad)} rows with an outcome other than {list(OUTCOMES)}, e.g. "
                        f"{bad['outcome'].unique()[:3].tolist()}")
    b = df[df["outcome"] == "bill"]
    loc = b["token"].map(location["block"]) if len(b) else pd.Series(dtype=object)
    moved = (loc.notna() & (loc != REVIEW) & (loc != b["block"]))
    chosen = loc == REVIEW
    positive = (b["qty"] > 0) & np.isfinite(b["qty"])
    cat = project.catalogue
    metre_names = set(cat.loc[cat["unit"] == "m", "key"])
    piece_in_metres = ((b["unit"] == "m") & ~b["designation"].map(norm).isin(metre_names)
                       if ifc_class in DISCRETE_PIECE_CLASSES else pd.Series(False, index=b.index))
    for msg, mask in [("block is not a fillable template block", ~b["block"].isin(project.fillable)),
                      ("empty designation", b["designation"].str.strip() == ""),
                      ("unit not m or kpl", ~b["unit"].isin({"m", "kpl"})),
                      ("quantity missing, not positive or not finite", ~positive),
                      ("unit kpl (whole pieces) with a quantity that is not a whole number; count pieces, never a "
                       "length or a share", (b["unit"] == "kpl") & positive & ((b["qty"] - b["qty"].round()).abs() > 1e-6)),
                      (f"{ifc_class} is a discrete piece billed in metres under a name of no metre family of the "
                       f"catalogue; bill it in kpl under a piece family, or send it to review when the catalogue has "
                       f"none (never a length of a fitting, valve or device)", piece_in_metres),
                      ("block differs from the location stage's block and has no block_reason",
                       moved & (b["block_reason"].str.strip() == "")),
                      ("the location stage left the block to review; say in block_reason why this block",
                       chosen & (b["block_reason"].str.strip() == ""))]:
        if mask.any():
            problems.append(f"{int(mask.sum())} billed rows: {msg}, e.g. {b.loc[mask, 'token'].head(3).tolist()}")
    nb = df[df["outcome"].isin({"exclude", "review"})]
    if (nb["rule"].str.strip() == "").any():
        problems.append(f"{int((nb['rule'].str.strip() == '').sum())} rows not billed have no rule")
    parts = [b.assign(source="elements").groupby(["block", "designation", "unit", "source"], as_index=False)
             .agg(qty=("qty", "sum"), elements=("token", "size"))]
    d = None
    if derived is not None and len(pd.DataFrame(derived)):
        d = _frame(derived)
        for c in DCOLS:
            if c not in d.columns:
                d[c] = ""
        d["qty"] = pd.to_numeric(d["qty"], errors="coerce")
        for c in DCOLS:
            if c != "qty":
                d[c] = d[c].fillna("").astype(str)
        for msg, mask in [("block is not a fillable template block", ~d["block"].isin(project.fillable)),
                          ("empty designation", d["designation"].str.strip() == ""),
                          ("unit not m or kpl", ~d["unit"].isin({"m", "kpl"})),
                          ("quantity missing, not positive or not finite", ~((d["qty"] > 0) & np.isfinite(d["qty"]))),
                          ("no convention named", d["convention"].str.strip() == ""),
                          ("no basis (how they were counted)", d["basis"].str.strip() == "")]:
            if mask.any():
                problems.append(f"{int(mask.sum())} derived rows: {msg}")
        if ifc_class:
            owners = d["designation"].map(lambda x: project.billing_classes.get(norm(x), ()))
            other = owners.map(bool) & ~owners.map(lambda o: ifc_class in o)
            if other.any():
                ex = "; ".join(f"{des} ({', '.join(o)})" for des, o in
                               dict(zip(d.loc[other, "designation"], owners[other])).items())
                problems.append(f"{int(other.sum())} derived rows name items the pack bills from another class: "
                                f"{ex[:600]}. Do not derive an item another class models; that class counts it.")
        parts.append(d.assign(source="derived").groupby(["block", "designation", "unit", "source"], as_index=False)
                     .agg(qty=("qty", "sum")).assign(elements=0))
    lines = pd.concat(parts, ignore_index=True).sort_values(["block", "designation", "unit", "source"])
    uo = project.unit_of
    wrong_unit = df[(df["outcome"] == "bill") & df["designation"].map(lambda x: norm(x) in uo)
                    & (df["unit"] != df["designation"].map(lambda x: uo.get(norm(x))))]
    if len(wrong_unit):
        problems.append(f"{len(wrong_unit)} billed rows have a unit other than their vocabulary family's, e.g. "
                        f"{wrong_unit[['designation', 'unit']].drop_duplicates().head(4).values.tolist()}")
    raw = unconverted(df, raw_lengths, unit_factor)
    if raw:
        problems.append(f"billed metres equal the raw value of a length property in project units (1 unit = "
                        f"{unit_factor:g} m), i.e. not converted: {raw}")
    pre = prerounded(project, df, features, raw_lengths, unit_factor)
    if pre:
        ex = "; ".join(f"{tok}: {q:g} m vs measured {m:g} m (stick {s:g} m)" for tok, _, q, m, s in pre[:3])
        problems.append(f"{len(pre)} billed metre rows appear pre-rounded to a stick multiple (join applies stick "
                        f"rounding afterwards; report measured metres, e.g. {ex}). In submit statements, note that "
                        f"join applies the rounding rule.")
    cat_problems, off_cat, unanswered = catalogue_check(project, lines, off_catalogue)
    problems += cat_problems
    declared = {}
    if features is not None:  # an agent's table; a person's edit in the workspace and older runs are not held to these
        if (b["rule"].str.strip() == "").any():
            problems.append(f"{int((b['rule'].str.strip() == '').sum())} billed rows have no rule: name the rule or "
                            f"reason that gives each row its name and quantity")
        scope_problems, declared = scope_check(features, df, scope)
        problems += scope_problems
    res = {"ok": not problems, "problems": problems, "notes": notes, "elements": len(df),
           "outcomes": {k: int(v) for k, v in df["outcome"].value_counts().items()},
           "block_moved_from_location": int(moved.sum()), "block_chosen_where_location_review": int(chosen.sum()),
           "lines": len(lines),
           "blocks_used": int(lines["block"].nunique()),
           "metres": round(float(lines.loc[lines.unit == "m", "qty"].sum()), 2),
           "pieces": round(float(lines.loc[lines.unit == "kpl", "qty"].sum()), 2),
           "derived_lines": 0 if d is None else len(d),
           "billed_per_element": _per_element(df),
           "per_rule": {r: {k: int(v) for k, v in g["outcome"].value_counts().items()}
                        for r, g in df[df["rule"].str.strip() != ""].groupby("rule")},
           "conventions": sorted(set(d["convention"])) if d is not None else [],
           "off_catalogue": off_cat, "off_catalogue_unanswered": unanswered, "scope": declared}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "elements.csv", index=False)
        if d is not None:
            d.to_csv(out_dir / "derived.csv", index=False)
        lines.to_csv(out_dir / "lines.csv", index=False)
        (out_dir / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def _values(sel: dict) -> set[str]:
    v = sel.get("value")
    return {str(x) for x in (v if isinstance(v, (list, tuple, set)) else [v])}


def scope_check(features: pd.DataFrame, df: pd.DataFrame, scope: dict | None) -> tuple[list[str], dict]:
    """The agent's declaration of its exclude rules, ``scope``: {rule: {field, value}} (how the rule shows in this
    model; value may be a list) or {rule: {why}} (it shows in no one property). Python decides nothing about what a rule
    means: it refuses an exclude rule with no declaration, a declaration that matches no element, excluded rows the
    declaration does not reach, and matching rows left out of the rule with no ``note`` saying why they differ.
    Returns (problems, the declarations kept)."""
    scope = scope if isinstance(scope, dict) else {}
    t = df.drop_duplicates("token").set_index("token")
    rule = t["rule"].str.strip()
    excluded = t["outcome"] == "exclude"
    problems, kept = [], {}
    missing = sorted(set(rule[excluded]) - {""} - set(scope))
    if missing:
        problems.append(f"{len(missing)} exclude rules have no declaration in scope, e.g. {missing[:4]}. Give "
                        f"scope={{rule: {{'field': <column of c>, 'value': <value or list>}}}}, or {{'why': <text>}} "
                        f"when the rule shows in no one property")
    for r, sel in scope.items():
        if not isinstance(sel, dict) or not (sel.get("field") or str(sel.get("why", "")).strip()):
            problems.append(f"scope {r!r}: give field and value, or why")
            continue
        if not sel.get("field"):
            kept[r] = {"why": str(sel["why"]).strip()}
            continue
        if sel["field"] not in features.columns:
            problems.append(f"scope {r!r}: {sel['field']!r} is not a column of c")
            continue
        hit = t.index.intersection(features.index[features[sel["field"]].astype(str).isin(_values(sel))])
        if not len(hit):
            problems.append(f"scope {r!r}: no element of the class has {sel['field']} = {sel.get('value')!r}")
            continue
        kept[r] = {"field": sel["field"], "value": sorted(_values(sel))}
        mine = excluded & (rule == r)
        left = t.loc[hit][~mine.loc[hit] & (t.loc[hit, "note"].str.strip() == "")]
        if len(left):
            problems.append(f"scope {r!r}: {len(left)} elements with {sel['field']} = {sel.get('value')!r} are not "
                            f"excluded by it ({dict(Counter(left['outcome']))}), e.g. {left.index[:3].tolist()}. "
                            f"Exclude them by the rule, or say in note why these differ")
        beyond = t.index[mine].difference(hit)
        if len(beyond):
            problems.append(f"scope {r!r}: {len(beyond)} elements excluded by it do not have {sel['field']} = "
                            f"{sel.get('value')!r}, e.g. {beyond[:3].tolist()}. Correct the rows or the declaration")
    return problems, kept


def peer_scope_problems(table: pd.DataFrame, df: pd.DataFrame, declared: list[tuple[str, str, dict]]) -> list[str]:
    """``declared``: (class, rule, declaration) of the other classes. Elements of this class that carry a value another
    class excludes by, and are neither excluded nor explained in ``note``. Either class may be right, so a note ends it."""
    t = df.drop_duplicates("token").set_index("token")
    open_ = t[(t["outcome"] != "exclude") & (t["note"].str.strip() == "")]
    out = []
    for cls, rule, sel in declared:
        if sel.get("field") not in table.columns or sel["field"] in POSITION:
            continue
        hit = open_.index.intersection(table.index[table[sel["field"]].astype(str).isin(_values(sel))])
        if len(hit):
            out.append(f"{cls} excludes {sel['field']} = {sel['value']} by rule {rule!r}; {len(hit)} of your elements "
                       f"carry that value ({dict(Counter(open_.loc[hit, 'outcome']))}), e.g. {hit[:3].tolist()}. "
                       f"Exclude them by the same stated rule, or say in note why they differ")
    return out


def _host_patterns(project: Project) -> list[re.Pattern]:
    """The name patterns of the vocabulary that take the host's size (`<host size>`), as regexes on the folded name."""
    out = []
    for f in project.vocabulary.get("families", []):
        for alt in re.split(r"\s+\|\s+", str(f.get("pattern") or "")):
            if "<host size>" not in alt:
                continue
            parts = re.split(r"(<[^>]+>|\[[^\]]*\])", alt.strip().upper())
            rx = "".join(r"(?P<size>\d+(?:X\d+)*)" if p == "<HOST SIZE>" else r"\S*?" if p.startswith("<")
                         else f"(?:{re.escape(p[1:-1])})?" if p.startswith("[") else re.escape(p) for p in parts)
            out.append(re.compile(rx))
    return out


def host_size_check(project: Project, df: pd.DataFrame, covers: pd.DataFrame,
                    host_names: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Billed rows whose name takes its host's size. ``covers``: covering, covered; ``host_names``: token -> billed
    designation of the other classes. Returns (rows whose size is not in the host's line, with `host`; tokens that could
    not be checked: no host link, or the host is not billed). A number that is the host's in the name is not judged."""
    pats = _host_patterns(project)
    b = df[df["outcome"] == "bill"].drop_duplicates("token")
    if not pats or b.empty:
        return b.iloc[0:0].assign(host=""), []
    size = {}
    for name in b["designation"].unique():
        m = next((m for m in (p.fullmatch(norm(name)) for p in pats) if m), None)
        if m:
            size[name] = re.findall(r"\d+", m.group("size"))
    b = b[b["designation"].isin(size)]
    host = b["token"].map(covers.drop_duplicates("covering").set_index("covering")["covered"]).map(host_names)
    known = host.notna()
    ok = pd.Series([set(size[d]) <= set(re.findall(r"\d+", str(h))) for d, h in zip(b["designation"], host)], index=b.index,
                   dtype=bool)
    return b[known & ~ok].assign(host=host[known & ~ok]), b.loc[~known, "token"].tolist()


def checked_dir(class_dir: Path) -> Path:
    """Where a class's latest clean table is: its newest check with 0 problems, else its final folder."""
    for d in sorted((class_dir / "checks").glob("check_*"), reverse=True):
        f = d / "check.json"
        if f.exists() and (d / "elements.csv").exists() and json.loads(f.read_text()).get("ok"):
            return d
    return class_dir / "final"


def declared_scope(class_dirs: list[Path]) -> list[tuple[str, str, dict]]:
    """(class, rule, declaration) of the given classes, where a declaration names a field."""
    out = []
    for c in class_dirs:
        f = checked_dir(c) / "check.json"
        if f.exists():
            out += [(c.name, r, s) for r, s in (json.loads(f.read_text()).get("scope") or {}).items() if s.get("field")]
    return out


def billed_names(class_dirs: list[Path]) -> pd.Series:
    """token -> designation billed by the given classes."""
    parts = []
    for c in class_dirs:
        f = checked_dir(c) / "elements.csv"
        if f.exists():
            e = pd.read_csv(f, keep_default_na=False, usecols=["token", "outcome", "designation"])
            parts.append(e[e["outcome"] == "bill"])
    return (pd.concat(parts).drop_duplicates("token").set_index("token")["designation"] if parts
            else pd.Series(dtype=object))


def peer_problems(project: Project, class_dir: Path, df: pd.DataFrame, table: pd.DataFrame,
                  covers: pd.DataFrame) -> list[str]:
    """What the submit of a class refuses, from the other classes of the run."""
    peers = [c for c in class_dir.parent.iterdir() if c.is_dir() and c != class_dir]
    out = peer_scope_problems(table, df, declared_scope(peers))
    bad, _ = host_size_check(project, df, covers, billed_names(peers))
    bad = bad[bad["note"].str.strip() == ""] if "note" in bad else bad
    if len(bad):
        ex = bad[["designation", "host"]].drop_duplicates().head(4).values.tolist()
        out.append(f"{len(bad)} billed rows name a size that is not in the billed line of the element they cover, e.g. "
                   f"{ex}. The name takes the host's size as printed on its line, not a measured diameter; correct "
                   f"the name, or say in note why this one differs")
    return out


def host_size_items(project: Project, class_dirs: list[Path], covers: pd.DataFrame) -> list[dict]:
    """Review items of the whole run: names whose size differs from the host's line, and names no check could reach."""
    names, out = billed_names(class_dirs), []
    for c in class_dirs:
        f = c / "final" / "elements.csv"
        if not f.exists():
            continue
        bad, unchecked = host_size_check(project, pd.read_csv(f, keep_default_na=False), covers, names)
        if len(bad):
            out.append({"stage": c.name, "where": "host size", "members": len(bad), "kind": "unsettled",
                        "what": f"{len(bad)} names carry a size that is not in the line of the element they cover"})
        if unchecked:
            out.append({"stage": c.name, "where": "host size", "members": len(unchecked), "kind": "unsettled",
                        "what": f"size not checked on {len(unchecked)} elements: no host link, or the host is not billed"})
    return out


def not_billed(class_dirs: list[Path]) -> pd.DataFrame:
    """Every rule that kept elements off the bill, with how many and how the agent found them in the model."""
    rows = []
    for c in class_dirs:
        f = c / "final" / "elements.csv"
        if not f.exists():
            continue
        e = pd.read_csv(f, keep_default_na=False)
        k = c / "final" / "check.json"
        scope = (json.loads(k.read_text()).get("scope") or {}) if k.exists() else {}
        for (o, r), g in e[e["outcome"] != "bill"].groupby(["outcome", "rule"]):
            s = scope.get(r) or scope.get(str(r).strip()) or {}
            how = f"{s['field']} = {', '.join(s['value'])}" if s.get("field") else s.get("why", "")
            rows.append({"ifc_class": c.name, "outcome": o, "rule": r, "elements": len(g), "how_found": how})
    return pd.DataFrame(rows, columns=["ifc_class", "outcome", "rule", "elements", "how_found"])


def closest(cat: pd.DataFrame, name: str, n: int = 3) -> list[str]:
    """Catalogue names nearest to a name: the same words count most, then the same numbers, then the text."""
    import difflib

    k = norm(name)

    def parts(x: str) -> tuple[Counter, Counter]:
        return Counter(re.findall(r"[^\d\sX/]+", x)), Counter(re.findall(r"\d+", x))

    words, nums = parts(k)

    def share(a: Counter, b: Counter) -> float:
        return sum((a & b).values()) / max(sum(a.values()), sum(b.values()), 1)

    def score(key: str) -> float:
        w, m = parts(key)
        return 2 * share(words, w) + share(nums, m) + 0.5 * difflib.SequenceMatcher(None, k, key).ratio()

    s = cat.assign(score=cat["key"].map(score)).sort_values("score", ascending=False)
    return s["name"].drop_duplicates().head(n).tolist()


def snap_listed(project: Project, cat: pd.DataFrame, name: str, family: dict) -> list:
    """When a name differs from catalogue names of its family only in the value of a parameter the pack lists under
    ``catalogue_snap`` (a value the conventions map onto catalogue values, e.g. a bend angle), with every other
    number the same: [parameter, those catalogue names]. Such a name cannot be answered as off-catalogue: the
    catalogue lists the size. Else []."""
    snap = [x for x in project.cfg.get("catalogue_snap") or [] if x in (family.get("parameters") or {})]
    if not snap:
        return []
    k = norm(name)
    words = Counter(re.findall(r"[^\d\sX/]+", k))
    nums = Counter(re.findall(r"\d+", k))
    vals = {x: {str(v) for v in (family["parameters"][x] or {}).get("values_seen") or []} for x in snap}
    seq = re.findall(r"\d+", k)
    same_place, any_place = {x: [] for x in snap}, {x: [] for x in snap}
    fam = cat[cat.family == family.get("id")]
    for key, nm in zip(fam["key"], fam["name"]):
        if Counter(re.findall(r"[^\d\sX/]+", key)) != words:
            continue
        kseq = re.findall(r"\d+", key)
        m = Counter(kseq)
        extra, miss = m - nums, nums - m
        if sum(extra.values()) != 1 or sum(miss.values()) != 1:
            continue
        v = next(iter(extra))
        at = len(kseq) == len(seq) and sum(a != b for a, b in zip(kseq, seq)) == 1  # the one number in its place
        for x in snap:
            if v in vals[x]:
                (same_place if at else any_place)[x].append(nm)
    for hits in (same_place, any_place):  # in its place first (the order of numbers may differ in other names)
        for x in snap:
            if hits[x]:
                return [x, ", ".join(sorted(hits[x])[:6])]
    return []


def catalogue_check(project: Project, lines: pd.DataFrame, answers: dict | None) -> tuple[list[str], dict, dict]:
    """Billed lines (elements and derived) whose designation is not in the project catalogue (project.catalogue).
    Each needs an answer {family: a vocabulary family id whose pattern the name follows, evidence: what in the
    elements' data gives each part of the name}; an answered name remains billed and goes to review, an unanswered
    one is a problem. Python finds no name; it shows the closest catalogue names. Returns (problems, answered,
    unanswered with their closest names)."""
    cat = project.catalogue
    if cat.empty or lines.empty:
        return [], {}, {}
    off = lines[~lines["designation"].map(norm).isin(set(cat["key"]))]
    if off.empty:
        return [], {}, {}
    fam = {f.get("id"): f for f in project.vocabulary.get("families", [])}
    ans = {norm(k): v for k, v in (answers or {}).items()}
    g = off.groupby("designation").agg(unit=("unit", "first"), qty=("qty", "sum"), blocks=("block", "nunique"))
    problems, done, open_, bad = [], {}, {}, []
    for d, r in g.iterrows():
        a = ans.get(norm(d))
        if not isinstance(a, dict):
            open_[d] = {"unit": r.unit, "qty": round(float(r.qty), 3), "closest": closest(cat, d)}
            continue
        f, ev = fam.get(str(a.get("family"))), str(a.get("evidence", "")).strip()
        listed = snap_listed(project, cat, d, f) if f is not None else []
        if f is None or not ev:
            bad.append(f"{d}: needs family (one of the vocabulary's family ids) and evidence")
        elif f.get("unit") and f["unit"] != r.unit:
            bad.append(f"{d}: billed in {r.unit}, family {f['id']} is billed in {f['unit']}. If no family bills this item "
                       f"in {r.unit}, send its elements to review; never change the unit or the quantity to fit a family")
        elif listed:
            bad.append(f"{d}: the catalogue lists this size with other values of {listed[0]} ({listed[1]}); "
                       f"map the element to those as the conventions state (e.g. split into catalogue pieces), "
                       f"not to a name of its own")
        else:
            done[d] = {"family": f["id"], "pattern": f.get("pattern"), "evidence": ev, "unit": r.unit,
                       "qty": round(float(r.qty), 3)}
    if open_:
        ex = "; ".join(f"{d} ({v['qty']:g} {v['unit']}) -> {v['closest']}" for d, v in list(open_.items())[:10])
        problems.append(
            f"{len(open_)} billed designations are not in the catalogue (project.catalogue): {ex}. Pick the "
            f"catalogue name the element's own data gives. Where none fits, answer the name in check(..., "
            f"off_catalogue={{designation: {{'family': <family id>, 'evidence': <what in the data gives each part of "
            f"the name>}}}}); it remains billed and goes to review. Never make up a name, a size or an angle. The full "
            f"list is in the check's off_catalogue_unanswered.")
    if bad:
        problems.append("off_catalogue answers: " + "; ".join(bad[:8]))
    return problems, done, open_


def _per_element(df: pd.DataFrame) -> dict:
    """Billed quantity of one element, per unit: median, 99th percentile, largest (with its token). A fact to judge
    against the element's physical size, not a rule."""
    b = df[df["outcome"] == "bill"]
    out = {}
    for u, g in b.groupby("unit"):
        q = pd.to_numeric(g["qty"], errors="coerce").dropna()
        if len(q):
            out[u] = {"elements": int(len(q)), "median": round(float(q.median()), 3),
                      "p99": round(float(q.quantile(0.99)), 3), "max": round(float(q.max()), 3),
                      "max_token": str(g.loc[q.idxmax(), "token"])}
    return out


def print_result(res: dict) -> None:
    for p in res.get("problems", []):
        print("PROBLEM:", p)
    for n in res.get("notes", []):
        print("note:", n)
    keep = ("elements", "outcomes", "block_moved_from_location", "block_chosen_where_location_review", "lines",
            "blocks_used", "metres", "pieces",
            "derived_lines", "billed_per_element")
    print(json.dumps({k: res[k] for k in keep if k in res}, ensure_ascii=False))
    if res.get("off_catalogue"):
        print(f"answered names not in the catalogue (billed, go to review): {sorted(res['off_catalogue'])[:12]}")


# ---------------------------------------------------------------- join

RULE_CRITERIA = ("families", "kinds", "disciplines", "name_contains", "name_regex")


def scoped_rounding_rule(project: Project, rule: dict) -> dict:
    """A rounding rule with a stick that names no criterion would round every metre line, a fitting or valve billed in
    metres too (2026-12-01): it is scoped to the project's rounding kinds (else duct and pipe), to those of them the
    catalogue holds when it holds any. Any other rule is returned as it is."""
    if float(rule.get("stick_m") or 0) <= 0 or any(rule.get(k) for k in RULE_CRITERIA):
        return rule
    kinds = list(project.rounding.get("kinds") or ["duct", "pipe"])
    have = set(project.catalogue["kind"].dropna().map(str))
    return {**rule, "kinds": [k for k in kinds if k in have] or kinds}


def _stick_lookup(project: Project):
    """Return a callable designation -> stick length in metres (0.0 = not rounded)."""
    r = project.rounding
    stick, kinds = float(r.get("stick_m") or 0), set(r.get("kinds") or [])
    rules = [scoped_rounding_rule(project, x) for x in project.cfg.get("rounding_rules") or r.get("rules") or []]
    kind_of = project.kind_of
    if not rules:
        return lambda name: stick if (stick and kind_of.get(norm(name)) in kinds) else 0.0
    cat = project.catalogue
    family_of, disc_of = dict(zip(cat["key"], cat["family"])), dict(zip(cat["key"], cat["discipline"]))

    def _stick(name: str) -> float:
        key = norm(name)
        kind = kind_of.get(key)
        facts = {"families": family_of.get(key), "kinds": kind, "disciplines": disc_of.get(key)}
        rule = next((x for x in rules if rule_matches(x, name, facts)), None)
        return float(rule.get("stick_m") or 0) if rule else (stick if kind in kinds else 0.0)

    return _stick


def stick_for(project: Project, designation: str) -> float:
    """Stick rounding length (metres) for one designation under ``project``, or 0.0 if unrounded."""
    return _stick_lookup(project)(str(designation))


def rounded(project: Project, lines: pd.DataFrame) -> pd.Series:
    """Billed quantity: metres of the project's rounding kinds up to whole sticks per block x designation. With
    ``rounding_rules`` (project.yaml or the run's compiled rules) a metre line takes the stick of the first rule that
    matches it (families, kinds, disciplines, name_contains, name_regex; stick_m 0 = not rounded); a line no rule
    matches falls back to ``rounding``."""
    out = lines["qty"].astype(float).copy()
    stick_of = _stick_lookup(project)
    for i in lines.index[lines["unit"] == "m"]:
        s = stick_of(str(lines.at[i, "designation"]))
        if s > 0:
            out.at[i] = math.ceil(out.at[i] / s - 1e-9) * s
    return out


def rule_matches(rule: dict, name: str, facts: dict) -> bool:
    """A rounding rule's criteria against one designation: every criterion it names must hold."""
    if any(rule.get(k) and str(v) not in map(str, rule[k]) for k, v in facts.items()):
        return False
    if rule.get("name_contains") and not any(str(x).lower() in name.lower() for x in rule["name_contains"]):
        return False
    return not rule.get("name_regex") or bool(re.search(rule["name_regex"], name, re.I))


NULL_LIKE = {"ABSENT", "", "None", "nan", "<NA>", "EXPLICIT NULL", "NOTDEFINED"}  # IFC and table empties
POSITION = {"x", "y", "z", "x_axis", "z_axis", "storey", "floor", "floor_class", "floor_via", "floor_z", "band",
            "off_band"}  # where an element is: the location stage's matter, not a scope rule's


def scope_contradictions(table: pd.DataFrame, outcomes: pd.DataFrame, min_n: int = 20, share: float = 0.95,
                         match: float = 0.9, max_values: int = 30) -> list[dict]:
    """Exclude rules of one class whose elements another class bills (element properties only, not position).
    For every exclude rule of a class (``outcomes``: token, ifc_class, outcome, rule), the feature value of
    ``table`` (token x features) that best matches the excluded elements (Jaccard >= ``match``) stands for the
    rule; a class that bills at least ``min_n`` elements carrying that value with share >= ``share`` is listed.
    Review signal only: either class may be right."""
    o = outcomes.set_index("token")
    t = table.reindex(o.index).astype(str)
    cols = [c for c in t.columns if c not in POSITION and 2 <= t[c][~t[c].isin(NULL_LIKE)].nunique() <= max_values]
    out = []
    for (cls, rule), g in o[o.outcome == "exclude"].groupby(["ifc_class", "rule"]):
        if len(g) < min_n:
            continue
        mine = t.index[o.ifc_class == cls]
        excl = set(g.index)
        best = None
        for c in cols:
            for v, idx in t.loc[mine, c].groupby(t.loc[mine, c]).groups.items():
                if v in NULL_LIKE:
                    continue
                inter = len(excl & set(idx))
                jac = inter / len(excl | set(idx))
                if jac >= match and (best is None or jac > best[2]):
                    best = (c, v, jac)
        if best is None:
            continue
        c, v, jac = best
        other = o[(o.ifc_class != cls) & (t[c] == v) & o.outcome.isin(["bill", "exclude"])]
        for ocls, og in other.groupby("ifc_class"):
            nb = int((og.outcome == "bill").sum())
            if nb >= min_n and nb / len(og) >= share:
                out.append({"stage": "join", "where": f"{c} = {v}", "members": nb, "kind": "unsettled",
                            "billing_class": ocls, "excluding_class": cls, "rule": rule, "excluded": len(g),
                            "what": f"{cls} excludes these by rule {rule!r} ({len(g)} elements, match {jac:.2f}); "
                                    f"{ocls} bills {nb} elements with the same value. A scope rule applied in one "
                                    f"class only?"})
    return out


def class_outcomes(class_dirs: list[Path]) -> pd.DataFrame:
    """token, outcome, rule, block, ifc_class of every class agent's final elements."""
    parts = [pd.read_csv(c / "final" / "elements.csv", keep_default_na=False)[["token", "outcome", "rule", "block"]]
             .assign(ifc_class=c.name) for c in class_dirs if (c / "final" / "elements.csv").exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["token", "outcome", "rule", "block", "ifc_class"])


def file_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha1(path.read_bytes()).hexdigest()


def location_versions(run_dir: Path) -> dict[str, Path]:
    """sha1 -> location.csv of the run's current location step and of earlier ones kept in _wave*/location."""
    paths = [run_dir / "location" / "final" / "location.csv"] + sorted(run_dir.glob("_wave*/location/final/location.csv"))
    return {file_sha(p): p for p in paths if p.exists()}


def seen_location(run_dir: Path, class_dir: Path, versions: dict[str, Path]) -> Path:
    """The location.csv a class agent worked from: the version its run_meta records (location_sha1); for a run that
    records none, the earliest kept version."""
    meta = class_dir / "run_meta.json"
    sha = json.loads(meta.read_text()).get("location_sha1") if meta.exists() else None
    if sha in versions:
        return versions[sha]
    kept = sorted(run_dir.glob("_wave*/location/final/location.csv"))
    return kept[0] if kept else run_dir / "location" / "final" / "location.csv"


def billed_elements(run_dir: Path, class_dirs: list[Path]) -> pd.DataFrame:
    """Billed element rows of every class (token, designation, unit, qty, block, block_reason, ifc_class) with the
    block of the location the class agent worked from (seen_block) and of the current location step (loc_block);
    relocated = the class worked from an earlier location step than the current one."""
    versions, cur = location_versions(run_dir), run_dir / "location" / "final" / "location.csv"
    blocks: dict[Path, pd.Series] = {}

    def of(p: Path) -> pd.Series:
        if p not in blocks:
            blocks[p] = (pd.read_csv(p, index_col="token", keep_default_na=False)["block"] if p.exists()
                         else pd.Series(dtype=object))
        return blocks[p]

    parts = []
    for c in class_dirs:
        f = c / "final" / "elements.csv"
        if not f.exists():
            continue
        el = pd.read_csv(f, keep_default_na=False)
        if "block_reason" not in el.columns:
            el["block_reason"] = ""
        el = el[el.outcome == "bill"][["token", "designation", "unit", "qty", "block", "block_reason"]].copy()
        seen = seen_location(run_dir, c, versions)
        el["ifc_class"], el["relocated"] = c.name, seen != cur
        el["seen_block"], el["loc_block"] = el.token.map(of(seen)), el.token.map(of(cur))
        parts.append(el)
    cols = ["token", "designation", "unit", "qty", "block", "block_reason", "ifc_class", "relocated", "seen_block",
            "loc_block"]
    b = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    b["qty"] = pd.to_numeric(b["qty"], errors="coerce").fillna(0.0)
    return b


def final_blocks(b: pd.DataFrame, covers: pd.DataFrame | None = None) -> pd.DataFrame:
    """The block each billed element is billed on (final_block) and where it comes from (block_via):
    - class: the class agent's block;
    - location: a class that worked from an earlier location step takes the current one's block wherever that gives
      a block (the location step owns the block; the class agents' moves were its input).
    Coverings are billed like every element; host_block is the final block of the element a covering covers
    (IfcRelCoversBldgElements), reported, never applied (block_items lists the coverings billed elsewhere).
    Python applies the location step's rules; it chooses no block itself."""
    b = b.copy()
    fb, via = b["block"].astype(object).copy(), pd.Series("class", index=b.index, dtype=object)
    lb = b["loc_block"]
    take = b["relocated"].astype(bool) & lb.notna() & (lb != REVIEW) & (lb != "") & (lb != b["block"])
    fb[take], via[take] = lb[take], "location"
    b["final_block"], b["block_via"] = fb, via
    if covers is not None and len(b):
        host = covers.drop_duplicates("covering").set_index("covering")["covered"]
        per_token = pd.Series(fb.to_numpy(), index=b["token"].to_numpy())
        per_token = per_token[~per_token.index.duplicated()]
        b["host_block"] = b["token"].map(host).map(per_token)
        b["host_billed"] = b["token"].map(host).isin(per_token.index)
        b["covers_something"] = b["token"].isin(host.index)
    else:
        b["host_block"], b["host_billed"], b["covers_something"] = None, False, False
    return b


def block_items(b: pd.DataFrame) -> list[dict]:
    """Review items of final_blocks(): class blocks that no later step took, class moves the location step did not
    take, coverings whose element is not billed or is billed on another block, and elements billed on another block
    than they were named on."""
    out = []
    taken = b.relocated.astype(bool) & (b.block == b.loc_block)  # the later location step gives the same block
    own = b[(b.block_via == "class") & (b.block != b.seen_block) & ~taken
            & (b.block_reason.astype(str).str.strip() != "")]
    for (cls, blk, why), g in own.groupby(["ifc_class", "block", "block_reason"]):
        out.append({"stage": cls, "where": blk, "members": len(g), "kind": "unsettled",
                    "what": f"block set by the class agent, not the location step: {why}"})
    lost = b[(b.block_via == "location") & (b.block != b.seen_block)]
    for (cls, blk, fin, why), g in lost.groupby(["ifc_class", "block", "final_block", "block_reason"]):
        out.append({"stage": "join", "where": fin, "members": len(g), "kind": "unsettled", "billing_class": cls,
                    "what": f"{cls} moved these to {blk} ({why}); the later location step keeps them on {fin}."})
    orphan = b[b.covers_something.astype(bool) & ~b.host_billed.astype(bool)]
    for (cls, blk), g in orphan.groupby(["ifc_class", "final_block"]):
        out.append({"stage": "join", "where": blk, "members": len(g), "kind": "unsettled", "billing_class": cls,
                    "what": f"{len(g)} {cls} billed here cover an element that its class does not bill "
                            f"(IfcRelCoversBldgElements)."})
    apart = b[b.host_block.notna() & (b.host_block != b.final_block)]
    for (cls, blk, hb), g in apart.groupby(["ifc_class", "final_block", "host_block"]):
        out.append({"stage": "join", "where": blk, "members": len(g), "kind": "unsettled", "billing_class": cls,
                    "what": f"{len(g)} {cls} billed here cover elements billed on {hb} (IfcRelCoversBldgElements)."})
    moved = b[b.final_block != b.block]
    for cls, g in moved.groupby("ifc_class"):
        out.append({"stage": "join", "where": "class", "members": len(g), "kind": "unsettled", "billing_class": cls,
                    "what": f"{len(g)} {cls} billed on another block than their class agent named them on (block "
                            f"from the later location step). A name that depends on the block may need a look."})
    return out


def element_lines(b: pd.DataFrame) -> pd.DataFrame:
    """Lines (block x designation x unit x class) of the billed elements on their final blocks."""
    return (b.assign(source="elements").groupby(["final_block", "designation", "unit", "source", "ifc_class"],
                                                 as_index=False)
            .agg(qty=("qty", "sum"), elements=("token", "size")).rename(columns={"final_block": "block"}))


def shared_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """Lines (block x designation x unit) billed from more than one source: two classes, or one class's modelled
    elements and derived lines. One row per line and source (ifc_class, source, qty, elements)."""
    g = lines.groupby(["block", "designation", "unit", "ifc_class", "source"], as_index=False).agg(
        qty=("qty", "sum"), elements=("elements", "sum"))
    n = g.groupby(["block", "designation", "unit"])["ifc_class"].transform("size")
    return g[n > 1].reset_index(drop=True)


def derived_once(project: Project, lines: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Derived lines of one block x designation x unit from more than one class (2026-10-24): the class the pack
    bills the item from (Project.billing_classes) keeps its line, the others are not billed and go to review with
    their quantities. Where the pack names none of those classes, all stay (shared_items reports the line)."""
    d = lines[lines["source"] == "derived"]
    key = ["block", "designation", "unit"]
    multi = d[d.groupby(key)["ifc_class"].transform("nunique") > 1]
    drop, items = [], []
    for (blk, des, u), g in multi.groupby(key):
        own = project.billing_classes.get(norm(des), ())
        keep = g[g["ifc_class"].isin(own)]
        if keep.empty:
            continue
        lost = g.drop(keep.index)
        drop += list(lost.index)
        part = lambda x: "; ".join(f"{r.ifc_class} {r.qty:g} {u}" for r in x.itertuples())
        items.append({"stage": "join", "where": blk, "members": 0, "kind": "unsettled",
                      "billing_classes": sorted(set(g["ifc_class"])),
                      "what": f"{des}: derived by more than one class; billed once, from {part(keep)} (the pack bills "
                              f"it from {', '.join(own)}); not billed: {part(lost)}."})
    return lines.drop(index=drop), items


def shared_items(sh: pd.DataFrame) -> list[dict]:
    """Review items of shared_lines(): one per line."""
    out = []
    for (blk, des, u), g in sh.groupby(["block", "designation", "unit"]):
        parts = "; ".join(f"{r.ifc_class} {r.source} {r.qty:g} {u}" for r in g.itertuples())
        out.append({"stage": "join", "where": blk, "members": int(g.elements.sum()), "kind": "unsettled",
                    "billing_classes": sorted(set(g.ifc_class)),
                    "what": f"{des}: billed from more than one source ({parts}). The same items counted twice, "
                            f"or different items under one name?"})
    return out


def predicted_items(class_dirs: list[Path]) -> list[dict]:
    """One review item per class and convention of its derived lines: a derived line is a prediction (counted by a
    stated rule, not read from modelled elements), so a person reviews it and may change the rule (2026-11-04)."""
    out = []
    for c in class_dirs:
        f = c / "final" / "derived.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, keep_default_na=False)
        if d.empty:
            continue
        d["qty"] = pd.to_numeric(d["qty"], errors="coerce").fillna(0.0)
        for conv, g in d.groupby("convention"):
            units = ", ".join(f"{q:g} {u}" for u, q in g.groupby("unit")["qty"].sum().items())
            out.append({"stage": c.name, "where": "derived", "members": 0, "kind": "predicted",
                        "what": f"{len(g)} predicted lines ({units}; {', '.join(sorted(set(g['designation'])))[:300]}) "
                                f"counted by {conv}, e.g. {g['basis'].iloc[0][:200]}"})
    return out


def measured_connectors(project: Project, b: pd.DataFrame, table: pd.DataFrame, joints: pd.DataFrame,
                        geometry: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Connectors counted from the measured joints (2026-11-13, pack ``connectors``), the same way in every block:
    a modelled connector is billed as an element by its class; where two straight pieces of a ``between`` class meet
    with no connector between them, or a billed piece is longer than one stick (``rounding.stick_m``), one connector
    is predicted per joint. A joint is ours when one side is billed and goes to that side's block. The name is the
    pack family's pattern with the piece's size (``geometry`` geom:section); a size the catalogue does not list, or a
    rectangular one, goes to review. Returns derived
    lines (source derived, ifc_class "joints") and review items."""
    cfg = project.cfg.get("connectors") or {}
    fam = [f for f in project.vocabulary.get("families", []) if f.get("id") == cfg.get("family")]
    if not fam or table is None or joints is None or geometry is None:
        return pd.DataFrame(columns=["block", "designation", "unit", "source", "qty", "elements", "ifc_class"]), []
    pattern, unit = fam[0]["pattern"], fam[0].get("unit", "kpl")
    listed = set(project.catalogue["key"])
    stick = float(project.rounding.get("stick_m") or 0)
    piece = set(table.index[table["ifc_class"].isin(cfg.get("between") or [])])
    billed = b.drop_duplicates("token").set_index("token")
    size = geometry["geom:section"].astype(str).str.split("/").str[0]

    rows, unlisted = [], Counter()

    def add(token, n, why):
        s = size.get(token, "")
        name = re.sub(r"<\w+>", s, pattern)
        if not s or "x" in s or norm(name) not in listed:
            unlisted[s or "?"] += n
            return
        rows.append({"block": billed.at[token, "final_block"], "designation": name, "why": why, "n": n})

    j = joints[joints["a"].isin(piece) & joints["b"].isin(piece)]
    for a, c in zip(j["a"], j["b"]):
        own = a if a in billed.index else c if c in billed.index else None
        if own is not None:
            add(own, 1, "joint")
    if stick > 0:
        for tok, r in billed[billed.index.isin(piece) & (billed["unit"] == "m")].iterrows():
            n = max(math.ceil(r["qty"] / stick - 1e-9) - 1, 0)
            if n:
                add(tok, n, "stick")
    d = pd.DataFrame(rows, columns=["block", "designation", "why", "n"])
    lines = d.groupby(["block", "designation"], as_index=False)["n"].sum().rename(columns={"n": "qty"}).assign(
        unit=unit, source="derived", elements=0, ifc_class="joints")
    n_joint, n_stick = int(d.loc[d.why == "joint", "n"].sum()), int(d.loc[d.why == "stick", "n"].sum())
    items = [{"stage": "join", "where": "derived", "members": 0, "kind": "predicted",
              "what": f"{n_joint + n_stick} connectors predicted from the measured joints: {n_joint} where two straight "
                      f"pieces meet with no modelled connector, {n_stick} inside billed pieces longer than {stick:g} m "
                      f"({cfg.get('rule', 'pack connectors')}). Modelled connectors are billed as elements."}]
    if unlisted:
        items.append({"stage": "join", "where": "derived", "members": int(sum(unlisted.values())), "kind": "unsettled",
                      "what": "connectors not billed, size not in the catalogue family "
                              f"{cfg.get('family')}: " + ", ".join(f"{k}: {v}" for k, v in unlisted.most_common())})
    return lines[["block", "designation", "unit", "source", "qty", "elements", "ifc_class"]], items


def class_lines(class_dirs: list[Path]) -> pd.DataFrame:
    """Every class agent's final lines with its ifc_class (block, designation, unit, source, qty, elements)."""
    parts = [pd.read_csv(c / "final" / "lines.csv", keep_default_na=False).assign(ifc_class=c.name)
             for c in class_dirs if (c / "final" / "lines.csv").exists()]
    parts = [x for x in parts if len(x)]
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["block", "designation", "unit", "source", "qty", "elements", "ifc_class"])
    for c in ("qty", "elements"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    return d


def join(project: Project, location_dir: Path, class_dirs: list[Path], out_dir: Path,
         table: pd.DataFrame | None = None, covers: pd.DataFrame | None = None,
         joints: pd.DataFrame | None = None, geometry: pd.DataFrame | None = None) -> dict:
    """``location_dir``: the location agent's folder (its review.json); ``class_dirs``: the class agents' folders;
    ``table`` (element facts) adds the scope review items; ``covers`` (covering -> covered) reports coverings billed on
    another block than what they cover (final_blocks, block_items). Writes class_lines.csv (the lines per class on their final blocks, what
    the building lines add up) and element_blocks.csv (every billed element's blocks and where they come from). A
    run's own template and compiled rules (runtime_setup.py, in the run folder) apply here too."""
    project.apply_runtime_overrides(location_dir.parent)
    compiled = location_dir.parent / "compiled_rules.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    review, classes = [], {}
    loc_review = json.loads((location_dir / "review.json").read_text())["review"] if (
        location_dir / "review.json").exists() else []
    review += [{"stage": "location", **it} for it in loc_review]
    for c in class_dirs:
        final = c / "final"
        meta = json.loads((c / "run_meta.json").read_text()) if (c / "run_meta.json").exists() else {}
        classes[c.name] = meta.get("status", "missing")
        if not (final / "lines.csv").exists():
            continue
        el = pd.read_csv(final / "elements.csv", keep_default_na=False)
        rv = el[el.outcome == "review"]
        for rule, g in rv.groupby("rule"):
            review.append({"stage": c.name, "where": "elements", "members": len(g), "kind": "unsettled",
                           "what": f"not billed, for review: {rule}"})
        if (c / "review.json").exists():
            review += [{"stage": c.name, **it} for it in json.loads((c / "review.json").read_text())["review"]]
    if table is not None:
        review += scope_contradictions(table, class_outcomes(class_dirs))
    b = final_blocks(billed_elements(location_dir.parent, class_dirs), covers)
    review += block_items(b)
    cl = class_lines(class_dirs)
    conn, conn_items = measured_connectors(project, b, table, joints, geometry)
    if conn_items:  # the measured count replaces any connector an agent derived
        fam = set(project.catalogue.loc[project.catalogue["family"] == project.cfg["connectors"]["family"], "key"])
        agent = (cl.source == "derived") & cl.designation.map(norm).isin(fam)
        if agent.any():
            conn_items.append({"stage": "join", "where": "derived", "members": 0, "kind": "predicted",
                               "what": f"{cl.loc[agent, 'qty'].sum():g} connectors an agent derived are replaced by "
                                       "the measured count"})
        cl = pd.concat([cl[~agent], conn], ignore_index=True)
    review += conn_items
    lines, once = derived_once(project, pd.concat([element_lines(b), cl[cl.source != "elements"]], ignore_index=True))
    review += once
    lines.to_csv(out_dir / "class_lines.csv", index=False)
    b.drop(columns=["block_reason"]).to_csv(out_dir / "element_blocks.csv", index=False)
    review += shared_items(shared_lines(lines[lines.ifc_class != "joints"]))  # a bare joint has no modelled connector
    review += off_catalogue_items(project, lines, class_dirs)
    review += predicted_items(class_dirs)
    if covers is not None:
        review += host_size_items(project, class_dirs, covers)
    nb = not_billed(class_dirs)
    nb.to_csv(out_dir / "not_billed.csv", index=False)
    bl = lines.groupby(["block", "designation", "unit"], as_index=False).agg(
        measured=("qty", "sum"), elements=("elements", "sum"),
        classes=("ifc_class", lambda s: ", ".join(sorted(set(s)))),
        sources=("source", lambda s: ", ".join(sorted(set(s)))))
    bl["billed"] = rounded(project, bl.rename(columns={"measured": "qty"}))
    review += off_template_items(project, bl)
    bl.to_csv(out_dir / "building_lines.csv", index=False)
    (out_dir / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1))
    books = workbooks(project, bl, out_dir, nb)
    res = {"classes": classes, "lines": len(bl), "metres_measured": round(float(bl.loc[bl.unit == "m", "measured"].sum()), 1),
           "metres_billed": round(float(bl.loc[bl.unit == "m", "billed"].sum()), 1),
           "pieces": round(float(bl.loc[bl.unit == "kpl", "measured"].sum()), 1), "review_items": len(review),
           "block_via": {k: int(v) for k, v in b.loc[b.final_block != b.block, "block_via"].value_counts().items()},
           "workbooks": books}
    if compiled.exists():
        res["compiled_rules_notes"] = json.loads(compiled.read_text(encoding="utf-8")).get("notes") or []
    (out_dir / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def off_template_items(project: Project, bl: pd.DataFrame) -> list[dict]:
    """One review item per block of the building lines that the template does not hold (the template changed after
    the location step): the workbooks fill template blocks only, so these lines are in no workbook."""
    gone = bl[~bl["block"].isin(project.blocks)]
    return [{"stage": "join", "where": "template", "members": int(g["elements"].sum()), "kind": "unsettled",
             "what": f"{len(g)} lines on '{blk}', a block the template does not hold, are in no workbook: the template "
                     "changed after the location step; run the location step again"}
            for blk, g in gone.groupby("block")]


def off_catalogue_items(project: Project, lines: pd.DataFrame, class_dirs: list[Path]) -> list[dict]:
    """One review item per class and designation billed under a name that is not in the catalogue, with the class
    agent's answer (family, evidence) where its final check has one."""
    known = set(project.catalogue["key"])
    off = lines[~lines["designation"].map(norm).isin(known)]
    if off.empty or not known:
        return []
    answers = {}
    for c in class_dirs:
        f = c / "final" / "check.json"
        if f.exists():
            answers[c.name] = json.loads(f.read_text()).get("off_catalogue") or {}
    out = []
    for (cls, d, u), g in off.groupby(["ifc_class", "designation", "unit"]):
        a = answers.get(cls, {}).get(d)
        why = (f"family {a['family']} ({a.get('pattern')}): {a['evidence']}" if a
               else "no answer (a run before the catalogue check)")
        out.append({"stage": cls, "where": "catalogue", "members": int(g["elements"].sum()), "kind": "unsettled",
                    "what": f"'{d}' ({g['qty'].sum():g} {u} in {g['block'].nunique()} blocks) is not in the "
                            f"catalogue; {why}"})
    return out


DYNAMIC_TEMPLATES = ("auto", "whole_building", "from_instructions")  # template modes of runtime_setup.py


def output_options(project: Project) -> dict[str, bool]:
    """Whether the workbooks leave out blocks and tabs with no billed line (2026-12-01): as project.yaml or the run's
    compiled rules state (``output_options``), else yes for a template the run built (runtime_setup.py) and no for a
    fixed company template, whose empty placeholders stay."""
    opts = project.cfg.get("output_options") or {}
    dynamic = project.cfg.get("template_mode") in DYNAMIC_TEMPLATES
    return {k: dynamic if opts.get(k) is None else bool(opts[k]) for k in ("omit_empty_blocks", "omit_empty_tabs")}


def workbooks(project: Project, bl: pd.DataFrame, out_dir: Path, nb: pd.DataFrame | None = None) -> list[str]:
    """The template filled: one workbook per discipline, tabs and blocks side by side, title + lines per block. Blocks
    and tabs with no billed line are left out where output_options says so; a discipline with no line at all keeps one
    sheet saying so (with the not-billed list, when there is one)."""
    import openpyxl
    from openpyxl.styles import Font

    opts, filled = output_options(project), set(bl["block"])
    paths = []
    for disc, tabs in project.template.items():
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        for tab, ids in tabs.items():
            if opts["omit_empty_blocks"]:
                ids = [b for b in ids if b in filled]
            if opts["omit_empty_tabs"] and not any(b in filled for b in ids):
                continue
            ws = wb.create_sheet(tab[:31])
            for i, bid in enumerate(ids):
                c = 1 + 3 * i
                ws.cell(1, c, bid.split(" | ", 2)[2]).font = Font(bold=True)
                ws.cell(2, c, "Suunittelunimike")
                ws.cell(2, c + 1, "Määrä M/KPL")
                sub = bl[bl.block == bid].sort_values(["unit", "designation"])
                for r, row in enumerate(sub.itertuples(), start=3):
                    ws.cell(r, c, row.designation)
                    ws.cell(r, c + 1, round(float(row.billed), 2))
                    if "derived" in str(row.sources):  # a predicted line (counted by a rule): flagged for review
                        ws.cell(r, c + 2, "predicted: review").font = Font(italic=True)
        if not wb.sheetnames:
            wb.create_sheet("E-BOM").append([f"No line was billed for {disc}."])
        if nb is not None and len(nb):
            ws = wb.create_sheet("Not billed")
            ws.append(["Class", "Outcome", "Rule", "Elements", "How the rule was found in the model"])
            for row in nb.itertuples(index=False):
                ws.append(list(row))
        p = out_dir / f"{disc}_E-BOM.xlsx"
        wb.save(p)
        paths.append(str(p))
    return paths
