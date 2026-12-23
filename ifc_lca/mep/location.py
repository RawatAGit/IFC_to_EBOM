"""Location stage of the MEP takeoff harness (2026-10-18): the contract and the check.

The location agent writes ONE LocationReport per building: the role of every storey and the template tabs it feeds,
and rules that send elements to template blocks. Python applies the rules to every element (first matching rule
wins) and reports what each rule caught. Python decides nothing: unmatched elements, unknown blocks and storeys left
out are problems; elements whose block lies outside the tabs the agent gave their storey are flagged for review.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ifc_lca.mep.project import Project, tab_of

REVIEW = "review"
COVERED = "covered_element"  # rule block: the block the element a covering covers ends in (o.table column `covers`)
FOLLOW = "follow:"  # rule block follow:<column>: the block the element whose token the column holds ends in
TOUCH_M = 0.05  # near:<class>:gap_m at most this = the element touches that segment (the touching fact of check())
OPS_NUM = ("gt", "ge", "lt", "le")


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Condition(_M):
    column: str = Field(description="a column of o.table (a feature such as pset:<set>/<prop>, ifc_class, x, y, z, "
                                    "floor, band, off_band ...) or a column you registered with o.derive (my:*)")
    op: Literal["equals", "in", "not_in", "contains", "present", "absent", "gt", "ge", "lt", "le"] = Field(
        description="equals / in / not_in / contains (case-insensitive) on the value as text; present / absent: has a "
                    "value or not; gt / ge / lt / le: numeric comparison")
    value: str | float | list[str] | None = None

    @model_validator(mode="after")
    def _shape(self):
        v = self.value
        ok = {"equals": isinstance(v, (str, int, float)), "contains": isinstance(v, str),
              "in": isinstance(v, list), "not_in": isinstance(v, list), "present": v is None,
              "absent": v is None}.get(self.op, isinstance(v, (int, float)) and not isinstance(v, bool))
        if not ok:
            raise ValueError(f"op {self.op!r} got value {v!r}: equals needs a value, contains a text, in / not_in a "
                             f"list, present / absent none, gt / ge / lt / le a number")
        return self


class StoreyRole(_M):
    storey: str = Field(description="the storey (or other spatial element) as named in o.storeys()")
    role: Literal["floor", "roof", "below_ground", "crawlspace", "datum", "other"]
    tabs: list[str] = Field(description="the template tabs its elements go to, as '<discipline> | <tab>'")
    note: str = ""


class Rule(_M):
    rule_id: str
    where: list[Condition] = Field(description="all must hold; [] = every element not taken by an earlier rule")
    block: str = Field(description="a template block id; 'review' when the evidence does not settle it; "
                                   "'covered_element': each element takes the block that the element it covers (o.table "
                                   "column `covers`, IfcRelCoversBldgElements) ends in; or 'follow:<column>': each "
                                   "element takes the block that the element whose token the column holds ends in (e.g. "
                                   "follow:near:<segment class>, the nearest segment of that class)")
    population: str = Field(description="the same selection in plain words")
    evidence: str = Field(description="what in the data or the inputs says these elements belong to this block")


class LocationReport(_M):
    storeys: list[StoreyRole] = Field(description="every storey of o.storeys(), with its role and tabs")
    rules: list[Rule] = Field(description="tried in order; an element belongs to the first rule it matches")
    open_questions: list[str] = Field(default_factory=list)


def _mask(t: pd.DataFrame, c: Condition) -> np.ndarray:
    col = t[c.column]
    if c.op in OPS_NUM:
        x = pd.to_numeric(col, errors="coerce")
        return {"gt": x > c.value, "ge": x >= c.value, "lt": x < c.value, "le": x <= c.value}[c.op].fillna(False).to_numpy()
    s = col.astype(str).where(col.notna(), "")
    empty = s.isin(["", "ABSENT", "None", "nan", "<NA>"])
    if c.op == "present":
        return (~empty).to_numpy()
    if c.op == "absent":
        return empty.to_numpy()
    low = s.str.lower()
    if c.op == "equals":
        return (low == str(c.value).lower()).to_numpy()
    if c.op == "contains":
        return low.str.contains(str(c.value).lower(), regex=False).to_numpy()
    vals = {str(v).lower() for v in c.value}
    hit = low.isin(vals).to_numpy()
    return hit if c.op == "in" else ~hit


def apply(t: pd.DataFrame, rules: list[Rule]) -> pd.DataFrame:
    """Per element: block and rule_id of the first matching rule (None where none matches)."""
    block = pd.Series(None, index=t.index, dtype=object)
    rid = pd.Series(None, index=t.index, dtype=object)
    for r in rules:
        m = np.ones(len(t), bool)
        for c in r.where:
            m &= _mask(t, c)
        new = m & block.isna().to_numpy()
        block[new], rid[new] = r.block, r.rule_id
    return pd.DataFrame({"block": block, "rule_id": rid})


def check(o, project: Project, report, out_dir: Path) -> dict:
    """Validate a LocationReport, apply it to every element and write location.csv + check.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = report.model_dump() if hasattr(report, "model_dump") else report
    raw = json.loads(json.dumps(raw, default=str))
    (out_dir / "location.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1))
    try:
        rep = LocationReport.model_validate(raw)
    except ValidationError as exc:
        return {"ok": False, "problems": [f"schema: {e['loc']}: {e['msg']}" for e in exc.errors()[:12]]}
    t = o.table
    problems: list[str] = []
    cols = {c.column for r in rep.rules for c in r.where}
    if cols - set(t.columns):
        problems.append(f"unknown columns {sorted(cols - set(t.columns))[:8]} (o.table columns or o.derive names)")
    ids = [r.rule_id for r in rep.rules]
    if len(set(ids)) < len(ids):
        problems.append("rule_id values repeat")
    follows = {r.block[len(FOLLOW):] for r in rep.rules if r.block.startswith(FOLLOW)}
    if follows - set(t.columns):
        problems.append(f"follow: columns not in o.table: {sorted(follows - set(t.columns))[:5]}")
    bad = sorted({r.block for r in rep.rules if r.block not in (REVIEW, COVERED) and not r.block.startswith(FOLLOW)
                  and r.block not in project.blocks})
    if bad:
        problems.append(f"blocks not in the template: {bad[:5]}")
    off = sorted({r.block for r in rep.rules if r.block in project.blocks and r.block not in project.fillable})
    if off:
        problems.append(f"blocks of tabs this run leaves empty ({sorted(project.not_filled)}): {off[:5]}")
    names = set(o.storeys()["name"])
    given = {s.storey for s in rep.storeys}
    if names - given:
        problems.append(f"storeys without a role: {sorted(names - given)}")
    if given - names:
        problems.append(f"storeys not in o.storeys(): {sorted(given - names)}")
    badtabs = sorted({tb for s in rep.storeys for tb in s.tabs if tb not in project.tabs})
    if badtabs:
        problems.append(f"tabs not in the template: {badtabs[:5]} (write '<discipline> | <tab>')")
    if problems:
        return _write(out_dir, {"ok": False, "problems": problems})
    a = apply(t, rep.rules)
    a["floor"], a["ifc_class"] = t["floor"], t["ifc_class"]
    a["block"] = a["block"].replace(COVERED, FOLLOW + "covers")
    follow = a["block"].fillna("").str.startswith(FOLLOW)
    if follow.any():
        col = a.loc[follow, "block"].str[len(FOLLOW):]
        host = pd.Series([t.at[i, c] if c in t.columns else None for i, c in col.items()], index=col.index)
        host = host.where(host.isin(t.index))
        for _ in range(8):  # an element may follow one that follows another
            hb = host.map(a["block"])
            done = hb.notna() & ~hb.fillna("").str.startswith(FOLLOW)
            a.loc[done[done].index, "block"] = hb[done]
            host = host[~done]
            if host.empty:
                break
        if len(host):
            problems.append(f"{len(host)} elements of follow rules have no element to follow that a rule places "
                            f"(empty column, a token not in o.table, or a follow loop), e.g. {list(host.index[:3])}; "
                            f"test the column")
            a.loc[host.index, "block"] = None
    unmatched = a["block"].isna() & ~follow
    if unmatched.any():
        problems.append(f"{int(unmatched.sum())} elements match no rule (e.g. {list(a.index[unmatched][:3])}); end "
                        f"with a rule whose where is [] and whose block is a block or 'review'")
    tabs_of = {s.storey: set(s.tabs) for s in rep.storeys}
    placed = a["block"].notna() & (a["block"] != REVIEW)
    outside = placed & ~pd.Series([tab_of(b) in tabs_of.get(f, set()) if isinstance(b, str) else True
                                   for b, f in zip(a["block"], a["floor"])], index=a.index)
    a["flag"] = np.where(outside, "tab_not_given_for_its_storey", "")
    a.drop(columns=["ifc_class"]).to_csv(out_dir / "location.csv", index_label="token")
    per_rule = a.groupby("rule_id", dropna=True).agg(elements=("block", "size"), block=("block", "first"))
    per_rule["classes"] = a.groupby("rule_id")["ifc_class"].agg(lambda s: {k: int(v) for k, v in s.value_counts().head(4).items()})
    per_rule["outside_storey_tabs"] = a.groupby("rule_id")["flag"].agg(lambda s: int((s != "").sum()))
    per_rule = per_rule.reindex([i for i in ids if i in per_rule.index])
    used = set(a["block"].dropna())
    cv = t["covers"].dropna() if "covers" in t else pd.Series(dtype=object)
    pair = pd.DataFrame({"covering": a.loc[cv.index, "block"], "covered": cv.map(a["block"])}).dropna()
    pair = pair[pair.covering != pair.covered]
    apart = {f"{x} <- {y}": int(n) for (x, y), n in pair.groupby(["covering", "covered"]).size()
             .sort_values(ascending=False).head(10).items()}
    touching = touching_another_block(t, a["block"])
    res = {"ok": not problems, "problems": problems, "elements": len(a),
           "to_review": int((a["block"] == REVIEW).sum()), "outside_storey_tabs": int(outside.sum()),
           "rules_matching_nothing": [i for i in ids if i not in per_rule.index],
           "per_rule": {i: {"elements": int(r.elements), "block": r.block, "classes": r.classes,
                            "outside_storey_tabs": int(r.outside_storey_tabs)} for i, r in per_rule.iterrows()},
           "per_block": {b: int(n) for b, n in a["block"].value_counts().items()},
           "template_blocks_with_no_element": [b for b in project.blocks if b in project.fillable and b not in used],
           "derived_columns_used": sorted(c for c in cols if c.startswith("my:")),
           "coverings_on_another_block": {"elements": int(len(pair)), "pairs": apart},
           "touching_a_segment_on_another_block": touching}
    if label_columns(t):
        res["against_cells"] = disagreement(t, a["block"])
    return _write(out_dir, res)


def touching_another_block(t: pd.DataFrame, block: pd.Series) -> dict:
    """Per near:<segment class> column: elements (not segments of a near class, not coverings) whose centre lies
    within TOUCH_M of that segment while the two end on different blocks, with the top class / block pairs. A fact:
    a piece on a segment usually sits where the segment is, but a block boundary can fall at a joint."""
    out = {}
    seg_classes = {c.split(":", 1)[1] for c in t.columns if c.startswith("near:") and not c.endswith(":gap_m")}
    for cls in sorted(seg_classes):
        col, gap = f"near:{cls}", f"near:{cls}:gap_m"
        m = (pd.to_numeric(t[gap], errors="coerce") <= TOUCH_M) & ~t["ifc_class"].isin(seg_classes)
        if "covers" in t:
            m &= t["covers"].isna()
        own, host = block[m], t.loc[m, col].map(block)
        diff = own.notna() & host.notna() & (own != host) & (own != REVIEW)
        if not diff.any():
            continue
        pairs = pd.DataFrame({"cls": t.loc[diff[diff].index, "ifc_class"], "own": own[diff], "host": host[diff]})
        out[col] = {"elements": int(diff.sum()),
                    "pairs": {f"{r.cls}: {r.own} <- {r.host}": int(n) for r, n in
                              pairs.value_counts().head(8).items() for r in [pd.Series(r, index=pairs.columns)]}}
    return out


def _write(out_dir: Path, res: dict) -> dict:
    (out_dir / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return res


def print_result(res: dict) -> None:
    if res.get("problems"):
        print("PROBLEMS:")
        for p in res["problems"]:
            print("  -", p)
    if "per_rule" not in res:
        return
    print(f"{res['elements']} elements; to review {res['to_review']}; block outside its storey's tabs "
          f"{res['outside_storey_tabs']}; rules matching nothing: {res['rules_matching_nothing'] or 'none'}")
    print("rule | elements | outside storey tabs | block | classes")
    for i, r in res["per_rule"].items():
        print(f"{i} | {r['elements']} | {r['outside_storey_tabs']} | {r['block']} | {r['classes']}")
    empty = res["template_blocks_with_no_element"]
    print(f"template blocks with no element ({len(empty)}): {empty[:40]}")
    cov = res.get("coverings_on_another_block") or {}
    if cov.get("elements"):
        print(f"coverings on another block than the element they cover (IfcRelCoversBldgElements): {cov['elements']}; "
              f"top pairs (covering block <- covered element's block): {cov['pairs']}")
    for col, r in (res.get("touching_a_segment_on_another_block") or {}).items():
        print(f"elements touching their {col} (gap <= {TOUCH_M} m) on another block than it: {r['elements']}; "
              f"top (class: own block <- segment's block): {r['pairs']}")
    if res.get("against_cells"):
        print_disagreement(res["against_cells"])


# ---------------------------------------------------------------- second look (2026-10-21)

def proposals(billed: pd.DataFrame) -> pd.DataFrame:
    """The class agents' block moves: billed elements (lines.billed_elements) on another block than the location step
    they worked from gave them, or with a block chosen where it left them to review. token, ifc_class, from_block,
    to_block, reason."""
    m = billed["block"] != billed["seen_block"]
    return (billed.loc[m, ["token", "ifc_class", "seen_block", "block", "block_reason"]]
            .rename(columns={"seen_block": "from_block", "block": "to_block", "block_reason": "reason"})
            .fillna({"from_block": REVIEW}).reset_index(drop=True))


MOVE_GROUP_MIN = 3  # move groups of at least this many elements need an answer at submit


def move_groups(prop: pd.DataFrame) -> pd.Series:
    """Elements per from -> to block, largest first."""
    return prop.groupby(["from_block", "to_block"]).size().sort_values(ascending=False)


def move_answers(prop: pd.DataFrame, located: pd.Series, answers: list) -> list[str]:
    """Problems of the location agent's answers to the moves: every group of at least MOVE_GROUP_MIN elements needs
    decision taken / kept / partly and a why, and the decision must match what its check does with the group (taken:
    at least 90 % of the group on to_block, kept: at most 10 %, partly: in between)."""
    given = {(str(a.get("from_block")), str(a.get("to_block"))): a for a in answers or [] if isinstance(a, dict)}
    out = []
    for (fr, to), n in move_groups(prop).items():
        if n < MOVE_GROUP_MIN:
            continue
        a = given.get((fr, to))
        share = float((located.reindex(prop.token[(prop.from_block == fr) & (prop.to_block == to)]) == to).mean())
        if a is None or not str(a.get("why", "")).strip():
            out.append(f"{fr} -> {to} ({n} elements, {share:.0%} on to_block in this check): no answer with a why")
            continue
        want = "taken" if share >= 0.9 else "kept" if share <= 0.1 else "partly"
        if a.get("decision") != want:
            out.append(f"{fr} -> {to}: answered {a.get('decision')!r} but this check puts {share:.0%} of the "
                       f"{n} elements on to_block ({want})")
    return out


def proposal_note(prop: pd.DataFrame, table: pd.DataFrame, seen: pd.Series, unit_m: float, near_m: float = 2.0,
                  groups: int = 25, statements: dict[str, str] | None = None) -> str:
    """The moves for the location agent, per from -> to block: elements by class, the most frequent reasons, the
    text of the input statements the reasons cite (by id), and the elements of the building within ``near_m`` metres
    of a moved element (placement points) that still sit on the from block, by class. Facts only."""
    from scipy.spatial import cKDTree

    xyz = table[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce") * unit_m
    moved_all = set(prop["token"])
    out = []
    sized = move_groups(prop)
    statements = statements or {}
    for (fr, to), n in sized.head(groups).items():
        g = prop[(prop.from_block == fr) & (prop.to_block == to)]
        cls = ", ".join(f"{k} {v}" for k, v in g.ifc_class.value_counts().items())
        why = "; ".join(f"'{str(r)[:160]}'" for r in g.reason.value_counts().head(2).index if str(r).strip())
        cited = sorted({i for r in g.reason.unique() for i in re.findall(r"\w+:\d+", str(r)) if i in statements})
        why += "".join(f"\n    {i}: {statements[i][:400]}" for i in cited)
        pts = xyz.reindex(g.token).dropna().to_numpy()
        cand = [t for t in seen.index[seen == fr] if t not in moved_all and t in xyz.index]
        near = ""
        if len(pts) and cand:
            c = xyz.loc[cand].dropna()
            d, _ = cKDTree(pts).query(c.to_numpy(), distance_upper_bound=near_m)
            hit = c.index[d <= near_m]
            if len(hit):
                near = (f" Within {near_m:g} m of a moved one and still on {fr}: {len(hit)} ("
                        + ", ".join(f"{k} {v}" for k, v in table.loc[hit, "ifc_class"].value_counts().head(6).items())
                        + ").")
        out.append(f"- {fr} -> {to}: {n} ({cls}). Reasons: {why or '(none given)'}.{near}")
    if len(sized) > groups:
        out.append(f"- ... {len(sized) - groups} smaller groups ({int(sized.iloc[groups:].sum())} elements) in "
                   f"proposals.csv")
    return "\n".join(out)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w[\w\-/]*", str(text).lower()) if len(w) >= 3}


def empty_block_facts(project: Project, located: pd.Series, systems: pd.DataFrame, empty: list[str],
                      tabs_shown: int = 3, max_chars: int = 7000) -> str:
    """For the template blocks a location check leaves empty: the pack lines that name a word of the block's title
    found in few titles; per tab, the blocks that did get elements with their IFC systems (IfcRelAssignsToGroup);
    and the pack lines that name a word of those systems found in few system names. Facts only."""
    titles = [b.split(" | ", 2)[2] for b in project.fillable]
    tshare = Counter(w for t in titles for w in _words(t))
    sysname = systems.drop_duplicates("token").set_index("token")["system"]
    sshare_names = set(sysname.dropna())
    sshare = Counter(w for s in sshare_names for w in _words(s))
    text = project.text_lines

    def named(words: set[str], limit: int) -> list[str]:
        """The first line of each file that names a word, then further lines, up to limit."""
        hits = [(f, f"  {f}:{i}: {' '.join(t.split())[:200]}") for f, i, t in text if words & _words(t)]
        first = list(dict(reversed(hits)).values())[::-1]
        pick = (first + [h for _, h in hits if h not in first])[:limit]
        return pick + ([f"  ... {len(hits) - len(pick)} more lines"] if len(hits) > len(pick) else [])

    def rare_title(b: str) -> frozenset:
        return frozenset(w for w in _words(b.split(" | ", 2)[2]) if tshare[w] <= len(titles) / 4)

    by_words: dict[frozenset, list[str]] = {}
    for b in empty:
        by_words.setdefault(rare_title(b), []).append(b)
    out = []
    for rare, bl in by_words.items():
        names = sorted({b.split(" | ", 2)[2] for b in bl})
        out.append(f"### {', '.join(repr(t) for t in names[:4])}: empty on {len(bl)} blocks of tabs "
                   f"{', '.join(sorted({b.split(' | ')[1] for b in bl})[:8])}")
        out += ["Pack lines naming " + (", ".join(sorted(rare)) if rare else "its title") + ":"] + (
            named(set(rare), 4) or ["  none"])
        systems_seen: Counter = Counter()
        for tab in sorted({tab_of(b) for b in bl})[:tabs_shown]:
            sib = located[located.astype(str).str.startswith(tab + " | ")]
            parts = []
            for blk, n in sib.value_counts().items():
                s = sysname.reindex(sib.index[sib == blk]).value_counts(normalize=True).head(3)
                systems_seen.update(s.index)
                parts.append(f"{blk.split(' | ', 2)[2]} {n} (" + ", ".join(f"{k} {v:.0%}" for k, v in s.items()) + ")")
            out.append(f"On {tab}: " + ("; ".join(parts) or "no element on this tab"))
        shown: set[frozenset] = set()
        for s in [k for k, _ in systems_seen.most_common(4)]:
            rare = frozenset(w for w in _words(s) if sshare[w] <= max(2, len(sshare_names) / 10))
            if rare and rare not in shown:
                shown.add(rare)
                out += [f"Pack lines naming {', '.join(sorted(rare))} (system '{s}'):"] + (named(set(rare), 3) or ["  none"])
        out.append("")
    txt = "\n".join(out)
    return txt if len(txt) <= max_chars else txt[:max_chars] + "\n... (clipped)"


# ---------------------------------------------------------------- blocks against the plan cells (2026-10-22)

MIN_GROUP = 5  # elements of one storey sharing a cell or label value before their blocks are compared
MAJORITY = 2 / 3  # share the most common block of such a group needs before the others count as disagreeing


def label_columns(t: pd.DataFrame) -> list[str]:
    """The columns disagreement() compares by default: the plan cell holding an element and every label of that
    cell's spaces (arch.py cell1:space:*, cell1:outline:*)."""
    return [c for c in ("cell1:id",) if c in t] + [c for c in t.columns if c.startswith(("cell1:space:",
                                                                                        "cell1:outline:"))]


def disagreement(t: pd.DataFrame, block: pd.Series, by: list[str] | None = None, min_group: int = MIN_GROUP,
                 majority: float = MAJORITY, inside_only: bool = True, examples: int = 4) -> dict:
    """Elements whose block differs from the block most elements of the same storey and discipline (the first part
    of the block id) with the same value of a column get (default: the plan cell holding them and each label of its
    spaces). Only elements inside a cell (cell1:distance 0) when inside_only, and never review. Facts for the agent
    and a reviewer: a rule can be right against the majority (a riser through a room); the count says where to look."""
    by = by or label_columns(t)
    m = block.reindex(t.index).notna() & (block.reindex(t.index) != REVIEW) & (block.reindex(t.index) != COVERED)
    if inside_only and "cell1:distance" in t:
        m &= pd.to_numeric(t["cell1:distance"], errors="coerce").eq(0)
    out = {}
    for col in [c for c in by if c in t]:
        b = block.reindex(t.index)[m].astype(str)
        d = pd.DataFrame({"floor": t.loc[m, "floor"], "disc": b.str.split(" | ", n=1, regex=False).str[0],
                          "value": t.loc[m, col], "block": b})
        d = d[d.value.notna() & ~d.value.astype(str).isin(["", "None", "nan", "ABSENT"])]
        if d.empty:
            continue
        key = ["floor", "disc", "value"]
        n = d.groupby(key + ["block"]).size().rename("n").reset_index()
        tot = n.groupby(key).n.transform("sum")
        top = n.sort_values("n", ascending=False).drop_duplicates(key).set_index(key)
        n = n.join(top.rename(columns={"block": "top", "n": "top_n"}), on=key)
        bad = n[(tot >= min_group) & (n.top_n / tot >= majority) & (n.block != n.top)].assign(total=tot)
        if bad.empty:
            out[col] = {"elements": 0, "groups": 0}
            continue
        bad = bad.sort_values("n", ascending=False)
        out[col] = {"elements": int(bad.n.sum()), "groups": int(bad[key].drop_duplicates().shape[0]),
                    "by_discipline": {k: int(v) for k, v in bad.groupby("disc").n.sum().items()},
                    "examples": [f"{r.floor} / {str(r.value)[:60]}: {r.n} on {r.block}, {r.top_n} of {r.total} on "
                                 f"{r.top}" for r in bad.head(examples).itertuples()]}
    return out


def print_disagreement(res: dict, cols: int = 6) -> None:
    rows = sorted(res.items(), key=lambda kv: -kv[1]["elements"])
    print("blocks against the plan cells (elements inside a cell whose block differs from what most elements of the "
          f"same storey and discipline with the same value get; >= {MIN_GROUP} elements, majority >= {MAJORITY:.0%}):")
    for col, r in rows[:cols]:
        disc = r.get("by_discipline") or {}
        print(f"  {col}: {r['elements']} elements in {r['groups']} groups"
              + (" (" + ", ".join(f"{k} {v}" for k, v in disc.items()) + ")" if len(disc) > 1 else "")
              + ("; e.g. " + " | ".join(r["examples"][:2]) if r.get("examples") else ""))
    if len(rows) > cols:
        print(f"  ... {len(rows) - cols} more columns; disagreement(check_id, by=[...]) shows any column")
