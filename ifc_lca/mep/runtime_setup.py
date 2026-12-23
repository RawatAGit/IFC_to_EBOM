"""Step 0 of a run, before any agent starts (2026-11-30): a block template for a pack that has none, and the stated
rules compiled into runtime parameters.

build_dynamic_template()  for a pack with ``template_mode`` auto (one block per catalogue discipline and storey, no
                          model call), whole_building (one block per catalogue discipline, no model call, no storeys)
                          or from_instructions (one model call reads BLOCK_INSTRUCTIONS.md with the model's storeys,
                          systems, which system is on which storey and the catalogue's disciplines; 2026-12-01: a
                          discipline the instructions ask for is kept, and blocks are grouped by apartment or zone).
                          Writes <run>/generated_template.json only.
compile_rules()           for a pack with ``dynamic_rules``: one model call turns the rules and conventions into
                          rounding rules, tabs left empty, catalogue-snapped parameters, a connector rule and
                          whether empty blocks and tabs stay in the workbooks, checked against the pack (a stick rule
                          that names no item is scoped to the straight-run kinds). Writes <run>/compiled_rules.json
                          only.

The pack folder is never changed; Project.apply_runtime_overrides() reads both files for the run. Both steps are
idempotent: a file already in the run folder is used as it is (compiled rules again when the rules text changed, by
its rules_sha, 2026-12-01). The agents still read the rules themselves: what does not compile remains with them and goes
to review.

plan_rerun()              (2026-12-01) one model call plans the smallest rerun for a person's feedback on a finished
                          run (join_only, classes, location, full), checked against the run's classes (validate_plan);
                          format_plan_ascii() draws it for the preview.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from ifc_lca.mep import lines
from ifc_lca.mep.project import COMPILED_RULES, GENERATED_TEMPLATE, Project

OUTPUT_OPTIONS = ("omit_empty_blocks", "omit_empty_tabs")  # lines.output_options; None = the rules say nothing
EMPTY_RULES = {"rounding_rules": [], "not_filled": [], "catalogue_snap": [], "connectors": None,
               "output_options": dict.fromkeys(OUTPUT_OPTIONS), "notes": []}
CRITERIA = ("families", "kinds", "disciplines", "name_contains")


# ---------------------------------------------------------------- model calls

def default_chat(log_dir: Path):
    """One model call per message list on the active provider row (scout.Chat), no tools; its usage goes to
    ``log_dir``/run_meta.json, where the run's cost is added up."""
    def call(messages: list[dict]) -> str:
        from ifc_lca.scout import scout as sc

        chat = sc.Chat()
        if chat.native:
            resp, usage = chat(messages, [], "auto")
        else:
            from openai import NOT_GIVEN

            resp, usage = chat(messages, NOT_GIVEN, NOT_GIVEN)
        log_dir.mkdir(parents=True, exist_ok=True)
        meta = {"stage": log_dir.name, "status": "done", "provider": chat.row.name, "model": chat.row.model,
                "turns": 1, **{k: usage.get(k, 0) for k in ("prompt", "cache_hit", "completion", "cost_usd")}}
        (log_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
        return resp.choices[0].message.content or ""
    return call


def parse_json(text: str) -> dict:
    """The JSON object of a model answer (markdown fences and text around it dropped)."""
    text = re.sub(r"```(?:json)?", "", str(text))
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON object in the answer")
    out = json.loads(text[a:b + 1])
    if not isinstance(out, dict):
        raise ValueError("the answer is not a JSON object")
    return out


# ---------------------------------------------------------------- template

@lru_cache(maxsize=1)
def _building(model: str):
    from ifc_lca.mep.facts import Building

    return Building(model)


def model_facts(project: Project) -> tuple[list[str], list[str]]:
    """The model's storey names (bottom up) and its most used system names."""
    from ifc_lca.mep.facts import FLOOR_CLASS

    o = _building(project.model)
    st = o.storeys()
    floors = st[st["ifc_class"] == FLOOR_CLASS] if (st["ifc_class"] == FLOOR_CLASS).any() else st
    storeys = list(dict.fromkeys(str(n).strip() for n in floors["name"] if str(n).strip()))
    systems = [str(s) for s in o.systems()["system"].dropna().value_counts().head(40).index]
    return storeys, systems


def storey_systems(project: Project, limit: int = 40) -> dict[str, list[str]]:
    """{storey: the systems with elements on it, most used first} (2026-12-01): which system is on which storey, so a
    template puts a system's block only where it has elements."""
    o = _building(project.model)
    s = o.systems().dropna(subset=["system"])
    s = s.assign(storey=s["token"].map(o.table["floor"]).astype(str).str.strip())
    s = s[~s["storey"].isin(["", "(none)", "nan", "None"])]
    return {str(k): [str(x) for x in g["system"].value_counts().head(limit).index]
            for k, g in s.groupby("storey", sort=False)}


def catalogue_disciplines(project: Project) -> list[str]:
    return sorted({str(x).strip() for x in project.catalogue["discipline"] if x and str(x).strip()}) or ["MEP"]


def discipline_kinds(project: Project) -> dict[str, list[str]]:
    """{catalogue discipline: the kinds of item it holds}: what each discipline code means, for the template step."""
    cat = project.catalogue
    return {d: sorted({str(k) for k in cat.loc[cat["discipline"].astype(str).str.strip() == d, "kind"] if k})
            for d in catalogue_disciplines(project)}


def storey_template(disciplines: list[str], storeys: list[str]) -> dict:
    """One tab and one block per storey in every discipline."""
    storeys = storeys or ["Building"]
    return {d: {s: [f"{d} | {s} | {s}"] for s in storeys} for d in disciplines}


def whole_building_template(disciplines: list[str]) -> dict:
    """One tab and one block for the whole building in every discipline."""
    return {d: {"Whole building": [f"{d} | Whole building | Whole building"]} for d in disciplines}


def _part(x) -> str:
    return re.sub(r"\s+", " ", str(x).replace("|", "/")).strip()


def _named(word: str, text: str) -> bool:
    """Whether a text names a discipline: any word of it (2 characters or more) starts a word of the text."""
    return any(re.search(rf"(?<!\w){re.escape(w)}", text, re.I) for w in re.findall(r"\w{2,}", word))


def normalise_template(raw: dict, disciplines: list[str], allow_extra_disciplines: bool = False,
                       instructions: str = "") -> tuple[dict, list[str]]:
    """{discipline: {tab: ["<discipline> | <tab> | <title>", ...]}} from a model's answer: block ids rebuilt from
    their keys (an item may be a title or a full id), disciplines outside the catalogue dropped. With
    ``allow_extra_disciplines`` (2026-12-01) one outside the catalogue is kept when the ``instructions`` name it (any
    when there are none): a person asked for its own workbook, and its items go to review until the catalogue has
    their names."""
    out, notes = {}, []
    for disc, tabs in raw.items():
        d = _part(disc)
        if d not in disciplines:
            if allow_extra_disciplines and (not instructions.strip() or _named(d, instructions)):
                notes.append(f"discipline {d!r} is not in the catalogue {disciplines}: kept, the instructions ask for "
                             f"it; its items go to review until the vocabulary has names for them")
            else:
                notes.append(f"discipline {d!r} is not in the catalogue {disciplines}: dropped")
                continue
        if not isinstance(tabs, dict):
            notes.append(f"discipline {d!r}: tabs are not a mapping: dropped")
            continue
        for tab, items in tabs.items():
            t = _part(tab)
            titles = [_part(str(i).split(" | ")[-1]) for i in (items if isinstance(items, list) else [items])]
            ids = list(dict.fromkeys(f"{d} | {t} | {x}" for x in titles if x))
            if t and ids:
                out.setdefault(d, {})[t] = ids
    return out, notes


def _zone_numbers(ids: list[str]) -> list[list[int]]:
    """The numbers of each block title, less those every block of the tab shares (a storey number in every title)."""
    nums = [[int(x) for x in re.findall(r"\d+", b.split(" | ", 2)[-1])] for b in ids]
    common = set.intersection(*(set(n) for n in nums)) if len(nums) > 1 else set()
    return [[x for x in n if x not in common] for n in nums]


def sort_template_blocks(template: dict) -> dict:
    """The blocks of each tab grouped by apartment or zone (2026-12-01): blocks whose titles carry no number of their
    own first (common areas), then by their first number, so all systems of one apartment sit side by side (T4, P4
    before T6, P6 instead of P6, P4, T6, T4); the given order is kept within one number. Tabs keep their order."""
    out = {}
    for d, tabs in template.items():
        out[d] = {}
        for t, ids in tabs.items():
            keys = _zone_numbers(ids)
            out[d][t] = [ids[i] for i in sorted(range(len(ids)), key=lambda i: (bool(keys[i]), keys[i][:1], i))]
    return out


TEMPLATE_PROMPT = """You set up the block template of a bill of materials for one building model. A block is one
group of lines of the bill (for example a storey, a zone or a system), and a tab holds blocks. Every discipline is
its own workbook. Answer with one JSON object only, no text around it:
{{"<discipline>": {{"<tab>": ["<discipline> | <tab> | <block title>", ...]}}}}

Use these disciplines (the contractor's catalogue, with the kinds of item each holds): {disciplines}. Map the
instructions' words onto them (for example ventilation or plumbing onto the discipline holding those kinds). Only
where the instructions ask for a discipline none of these holds, add it under the instructions' own word.
Base tabs and blocks on the user's instructions below, and on what the model holds:
- storeys, bottom up: {storeys}
- systems (most used first): {systems}
- systems with elements on each storey: {storey_systems}
Do not invent storeys or systems the model does not hold unless the instructions name them. Put a system's block only
on the storeys where it has elements. Keep all blocks of one apartment or zone next to each other on a tab (its supply
and exhaust systems side by side), common areas first.

The user's instructions:
{instructions}"""


def build_dynamic_template(project: Project, run_dir: Path, chat_fn=None) -> dict | None:
    """The run's template for a pack with template_mode auto, whole_building or from_instructions (None for any other
    pack); writes <run_dir>/generated_template.json, and the notes of a fallback to runtime_template/notes.json."""
    mode = project.cfg.get("template_mode")
    if mode not in ("auto", "whole_building", "from_instructions"):
        return None
    out = run_dir / GENERATED_TEMPLATE
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    discs = catalogue_disciplines(project)
    if mode == "whole_building":  # no model call, no storeys
        template = whole_building_template(discs)
        run_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(template, ensure_ascii=False, indent=1), encoding="utf-8")
        return template
    storeys, systems = model_facts(project)
    rel = (project.cfg.get("inputs") or {}).get("block_instructions") or "BLOCK_INSTRUCTIONS.md"
    path = project.dir / rel
    instructions = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    template, notes = None, []
    if mode == "from_instructions" and not instructions:
        notes.append("no block instructions in the pack: one block per discipline and storey")
    elif mode == "from_instructions":
        try:
            pairs = storey_systems(project)
        except Exception as exc:  # noqa: BLE001 - the prompt goes without them
            pairs, notes = {}, [f"systems per storey not read ({type(exc).__name__})"]
        prompt = TEMPLATE_PROMPT.format(disciplines=json.dumps(discipline_kinds(project), ensure_ascii=False),
                                        storeys=json.dumps(storeys, ensure_ascii=False),
                                        systems=json.dumps(systems, ensure_ascii=False),
                                        storey_systems=json.dumps(pairs, ensure_ascii=False) if pairs else "(not known)",
                                        instructions=instructions)
        try:
            chat = chat_fn or default_chat(run_dir / "runtime_template")
            template, more = normalise_template(parse_json(chat([{"role": "user", "content": prompt}])), discs,
                                                allow_extra_disciplines=True, instructions=instructions)
            template, notes = sort_template_blocks(template), notes + more
        except Exception as exc:  # noqa: BLE001 - a failed call falls back to the storey template, with a note
            notes.append(f"template from the instructions failed ({type(exc).__name__}: {str(exc)[:200]})")
        if not template:
            notes.append("no usable template in the answer: one block per discipline and storey")
    template = template or storey_template(discs, storeys)
    run_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(template, ensure_ascii=False, indent=1), encoding="utf-8")
    if notes:
        (run_dir / "runtime_template").mkdir(exist_ok=True)
        (run_dir / "runtime_template" / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    return template


# ---------------------------------------------------------------- rules

def rules_text(project: Project) -> str:
    """The pack's rules and conventions, each under its input key."""
    parts = []
    for key in ("rules", "conventions"):
        rel = (project.cfg.get("inputs") or {}).get(key)
        p = project.dir / rel if rel else None
        if p and p.is_file() and p.read_text(encoding="utf-8").strip():
            parts.append(f"## {key} ({p.name})\n\n{p.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(parts)


def catalogue_summary(project: Project, limit: int = 60) -> str:
    """One line per catalogue family: id, kind, discipline, unit, pattern, sample names, parameters."""
    params = {f.get("id"): sorted(f.get("parameters") or {}) for f in project.vocabulary.get("families", [])}
    lines = []
    for fam, g in project.catalogue.groupby("family", sort=False):
        r = g.iloc[0]
        lines.append(f"- {fam}: kind={r['kind']}, discipline={r['discipline']}, unit={r['unit']}"
                     + (f", pattern={r['pattern']}" if r["pattern"] else "")
                     + f", e.g. {', '.join(map(str, g['name'].head(3)))}"
                     + (f", parameters={params[fam]}" if params.get(fam) else ""))
    more = f"\n- ... {len(lines) - limit} more families" if len(lines) > limit else ""
    return "\n".join(lines[:limit]) + more


RULES_PROMPT = """Turn the stated rules of a bill-of-materials project into runtime parameters. Compile only what the
text states clearly; leave everything else to the agents (name it in notes). Answer with one JSON object only:
{{"rounding_rules": [{{"stick_m": <metres, 0 = not rounded>, "kinds": [...], "families": [...], "disciplines": [...],
   "name_contains": [...], "reason": "<the rule it comes from>"}}],
 "not_filled": ["<discipline> | <tab>", ...],
 "catalogue_snap": ["<family parameter>", ...],
 "connectors": null or {{"family": "<catalogue family id>", "between": ["<IFC class>", ...], "rule": "<rule id>"}},
 "output_options": {{"omit_empty_blocks": true | false | null, "omit_empty_tabs": true | false | null}},
 "notes": ["<what you compiled, and what you left to the agents>", ...]}}

rounding_rules: metres of matching lines are rounded up to whole sticks of stick_m (first matching rule wins; an empty
criterion matches anything); a rule that says some lines are not rounded has stick_m 0. A rule that rounds names what
it rounds (the kinds or families of straight runs such as ducts and pipes); one that names nothing is applied to the
project's straight-run kinds only, never to fittings, valves or other pieces. not_filled: template tabs the rules say
to leave empty. catalogue_snap: family parameters whose model values the rules map onto catalogue values (for example
an angle). connectors: only when the rules state joints or stick-length connectors of a catalogue family (for example
between straight duct pieces, IfcDuctSegment). output_options: true when the rules say template blocks (system
columns) or tabs with no lines are left out of the workbooks, false when they say to keep them as empty placeholders,
null when the rules say nothing about it.

Template tabs: {tabs}
Catalogue families:
{catalogue}

The rules:
{rules}"""


def _strings(x) -> list[str]:
    return [str(v).strip() for v in (x if isinstance(x, list) else [x] if x else []) if str(v).strip()]


def validate_rules(raw: dict, project: Project) -> dict:
    """The compiled parameters that hold against the pack; every dropped part is named in notes."""
    cat = project.catalogue
    known = {"families": set(map(str, cat["family"])), "kinds": set(map(str, cat["kind"])),
             "disciplines": set(map(str, cat["discipline"]))}
    params = {p for f in project.vocabulary.get("families", []) for p in (f.get("parameters") or {})}
    notes = _strings(raw.get("notes"))
    rounding = []
    for r in raw.get("rounding_rules") or []:
        try:
            stick = float(r.get("stick_m"))
        except (AttributeError, TypeError, ValueError):
            notes.append(f"rounding rule dropped (no stick_m): {r}")
            continue
        if stick < 0:
            notes.append(f"rounding rule dropped (negative stick_m): {r}")
            continue
        rule = {"stick_m": stick, **{k: _strings(r.get(k)) for k in CRITERIA}, "reason": str(r.get("reason") or "")}
        bad = {k: sorted(set(rule[k]) - known[k]) for k in known if set(rule[k]) - known[k]}
        if bad:
            notes.append(f"rounding rule dropped (not in the catalogue: {bad}): {rule['reason']}")
            continue
        if r.get("name_regex"):
            try:
                re.compile(str(r["name_regex"]))
                rule["name_regex"] = str(r["name_regex"])
            except re.error:
                notes.append(f"rounding rule dropped (bad name_regex {r['name_regex']!r}): {rule['reason']}")
                continue
        rule = {k: v for k, v in rule.items() if v or k == "stick_m"}
        scoped = lines.scoped_rounding_rule(project, rule)
        if scoped is not rule:
            notes.append(f"rounding rule {rule['reason']!r} names no item: applied to the kinds {scoped['kinds']} only, "
                         f"so fittings, valves and other pieces are never rounded to sticks")
        rounding.append(scoped)
    tabs = set(project.tabs)
    nf = _strings(raw.get("not_filled"))
    notes += [f"not_filled tab {t!r} is not in the template: dropped" for t in nf if t not in tabs]
    snap = _strings(raw.get("catalogue_snap"))
    notes += [f"catalogue_snap {p!r} is no family parameter: dropped" for p in snap if p not in params]
    conn = raw.get("connectors")
    if conn is not None:
        fam = str(conn.get("family", "")) if isinstance(conn, dict) else ""
        between = [c for c in _strings(conn.get("between")) if c.startswith("Ifc")] if isinstance(conn, dict) else []
        if fam in known["families"] and between:
            conn = {"family": fam, "between": between, "rule": str(conn.get("rule") or "compiled rules")}
        else:
            notes.append(f"connectors dropped (family not in the catalogue or no IFC class): {conn}")
            conn = None
    opts = raw.get("output_options") if isinstance(raw.get("output_options"), dict) else {}
    return {"rounding_rules": rounding, "not_filled": [t for t in nf if t in tabs],
            "catalogue_snap": [p for p in snap if p in params], "connectors": conn,
            "output_options": {k: _bool(opts.get(k), None) for k in OUTPUT_OPTIONS}, "notes": notes}


def rules_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def compile_rules(project: Project, run_dir: Path, chat_fn=None, force: bool = False) -> dict:
    """The pack's rules and conventions as runtime parameters (validate_rules), written to
    <run_dir>/compiled_rules.json with the hash of the rules text (rules_sha); no model call when the pack states no
    rules. A file of the same rules (or an older file with no hash) is used as it is unless ``force``; edited rules
    are compiled again. The returned parameters do not include the hash."""
    out = run_dir / COMPILED_RULES
    text = rules_text(project)
    sha = rules_sha(text)
    if out.exists() and not force:
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing.get("rules_sha") in (None, sha):
            existing.pop("rules_sha", None)
            return existing
    res = dict(EMPTY_RULES, notes=[])
    if text.strip():
        prompt = RULES_PROMPT.format(tabs=json.dumps(project.tabs, ensure_ascii=False),
                                     catalogue=catalogue_summary(project), rules=text)
        try:
            chat = chat_fn or default_chat(run_dir / "runtime_rules")
            res = validate_rules(parse_json(chat([{"role": "user", "content": prompt}])), project)
        except Exception as exc:  # noqa: BLE001 - nothing compiled: the agents read the rules themselves
            res["notes"] = [f"rules not compiled ({type(exc).__name__}: {str(exc)[:200]}); the agents read them"]
    run_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**res, "rules_sha": sha}, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ---------------------------------------------------------------- targeted rerun (2026-12-01)

SCOPES = ("join_only", "classes", "location", "full")

RERUN_PROMPT = """A person checked the E-BOM (bill of materials) of a finished takeoff run and asks for a fix. Plan the
smallest rerun that carries it out. Answer with one JSON object only, no text around it:
{{"scope": "join_only" | "classes" | "location" | "full",
 "classes": ["<IFC class>", ...],
 "recompile_rules": true | false,
 "reconcile": true | false,
 "suggested_rule": "<one clear rule sentence to add to the project rules, or empty>",
 "replaces_rule": "<the rule of the project rules now that suggested_rule changes, copied word for word, or empty>",
 "per_agent_notes": {{"<IFC class or location>": "<what that agent should do differently>"}},
 "explanation": "<one or two plain sentences for the person: what will run and why>",
 "warnings": ["<what the plan cannot promise>", ...]}}

How a run is made, cheapest first:
- join_only: Python rebuilds the lines from the agents' saved results: rounding, tabs left empty, connectors, whether
  blocks (system columns) and tabs with no lines are left out of the workbooks, and other parameters compiled from
  the rules. Enough when the fix is a stated rule Python applies (set recompile_rules and give the rule as
  suggested_rule): a request to remove empty tabs or columns is join_only with recompile_rules and a rule such as
  "Leave template tabs and blocks with no lines out of the workbooks." No agent runs.
- classes: one agent per IFC class decides scope, designation and quantity of its elements. Name only the classes the
  fix concerns (from the list below); reconcile (a cross-check between classes) is usually wanted.
- location: one agent decides on which floor and block (template block) every element is billed. For fixes of where
  lines are billed; every class's lines are then moved onto the new blocks by Python.
- full: everything again. Only when the fix changes the whole takeoff.
classes is [] for every scope but classes. per_agent_notes speak to the agents that run, in the person's terms.
When the fix changes a rule the project rules state, replaces_rule names that rule: the new rule takes its place, so
the rules never state both. Items in review because the catalogue has no name for them are fixed by new names in the
project vocabulary (the person adds them under "Add missing item family" on the review tab), then classes for those
element types: say so in explanation, and never suggest names yourself.

IFC classes of this run: {classes}
Template tabs: {tabs}
Catalogue families:
{catalogue}

The project rules now:
{rules}

Rules compiled for the run now:
{compiled}

Lines and review items the person marked (check "wrong" or a comment):
{marked}

The person's feedback:
{feedback}"""


def known_classes(project: Project, run_dir: Path) -> list[str]:
    """The IFC classes of a run: its class folders, else the classes of the converted model (none if not converted)."""
    have = sorted(p.name for p in (run_dir / "classes").glob("*") if p.is_dir())
    if have:
        return have
    try:
        from ifc_lca.scout.kit import classes

        return list(classes(project.model))
    except Exception:  # noqa: BLE001 - the model is not converted: no classes known
        return []


def _bool(x, default: bool | None) -> bool | None:
    if isinstance(x, bool):
        return x
    if isinstance(x, str) and x.strip().lower() in ("true", "yes", "1", "false", "no", "0"):
        return x.strip().lower() in ("true", "yes", "1")
    return default


def _marked_classes(marked: list[dict], known: list[str]) -> list[str]:
    """The known classes named in the marked rows (their `classes` field: "IfcA, IfcB")."""
    named = [c.strip() for m in marked for c in re.split(r"[,;\s]+", str(m.get("classes") or "")) if c.strip()]
    return [c for c in dict.fromkeys(named) if c in known]


def validate_plan(raw: dict, known: list[str], marked: list[dict] | None = None, rules: str = "") -> dict:
    """A rerun plan that holds against the run: a known scope, only the run's classes (unknown ones dropped with a
    warning; a classes plan with none left takes the classes of the marked rows, else falls back to join_only), and a
    replaced rule only when the project ``rules`` hold it word for word (else the new rule is added, with a warning)."""
    marked = marked or []
    warnings = _strings(raw.get("warnings"))
    scope = str(raw.get("scope") or "").strip().lower()
    if scope not in SCOPES:
        raise ValueError(f"Could not plan fix: unknown scope {scope!r} (expected one of {list(SCOPES)})")
    asked = list(dict.fromkeys(_strings(raw.get("classes"))))
    bad = [c for c in asked if c not in known]
    if bad:
        warnings.append(f"not element types of this run, dropped: {bad}")
    classes = [c for c in asked if c in known] if scope == "classes" else []
    if scope == "classes" and not classes:
        classes = _marked_classes(marked, known)
        if classes:
            warnings.append(f"no valid element type in the plan: the marked lines' types are rerun: {classes}")
        else:
            warnings.append("no valid element type to rerun: only the E-BOM is rebuilt (join_only)")
            scope = "join_only"
    rule = str(raw.get("suggested_rule") or "").strip()
    replaces = str(raw.get("replaces_rule") or "").strip() if rule else ""
    if replaces and replaces not in rules:
        warnings.append(f"the rule to replace is not in the project rules word for word, so the new rule is added: "
                        f"{replaces!r}")
        replaces = ""
    notes = raw.get("per_agent_notes") if isinstance(raw.get("per_agent_notes"), dict) else {}
    agents = set(classes if scope == "classes" else known if scope == "full" else [])
    agents |= {"location"} if scope in ("location", "full") else set()
    dropped = sorted(str(k) for k in notes if str(k) not in agents)
    if dropped:
        warnings.append(f"notes for agents that do not run, dropped: {dropped}")
    return {"scope": scope, "classes": classes,
            "recompile_rules": _bool(raw.get("recompile_rules"), False) or bool(rule),
            "reconcile": _bool(raw.get("reconcile"), True) if scope == "classes" else False,
            "suggested_rule": rule, "replaces_rule": replaces,
            "per_agent_notes": {str(k): str(v).strip() for k, v in notes.items()
                                if str(k) in agents and str(v or "").strip()},
            "explanation": str(raw.get("explanation") or "").strip(), "warnings": warnings}


def plan_rerun(project: Project, run_dir: Path, feedback_text: str, marked_comments: list[dict] | None = None,
               chat_fn=None) -> dict:
    """The smallest rerun for a person's feedback on a finished run: one model call reads the feedback, the marked
    lines (tools/projects.marked_feedback), the run's classes, catalogue, rules and compiled rules, and answers a plan
    (validate_plan). Its usage goes to <runs>/<pack>/_rerun_plans/<tag>/, never into the run, which remains as it was.
    Raises ValueError when the call or its answer fails."""
    marked = marked_comments or []
    known = known_classes(project, run_dir)
    cp = run_dir / COMPILED_RULES
    compiled = cp.read_text(encoding="utf-8") if cp.exists() else "(none)"
    rules = rules_text(project)
    prompt = RERUN_PROMPT.format(classes=json.dumps(known), tabs=json.dumps(project.tabs, ensure_ascii=False),
                                 catalogue=catalogue_summary(project), rules=rules or "(none)",
                                 compiled=compiled[:6000],
                                 marked=json.dumps(marked, ensure_ascii=False, indent=1)[:8000] if marked else "(none)",
                                 feedback=str(feedback_text or "").strip() or "(none)")
    try:
        chat = chat_fn or default_chat(run_dir.parent / "_rerun_plans" / run_dir.name)
        raw = parse_json(chat([{"role": "user", "content": prompt}]))
    except Exception as exc:  # noqa: BLE001 - the page shows the error
        raise ValueError(f"Could not plan fix: {type(exc).__name__}: {str(exc)[:200]}") from exc
    return validate_plan(raw, known, marked, rules)


def plain_class(ifc_class: str) -> str:
    """IfcDuctSegment -> Duct segment."""
    words = re.findall(r"[A-Z][a-z0-9]*|[a-z0-9]+", re.sub(r"^Ifc", "", str(ifc_class)))
    return " ".join([words[0]] + [w.lower() for w in words[1:]]) if words else str(ifc_class)


def format_plan_ascii(plan: dict, total_classes: int, parent_rev: int = 1) -> str:
    """The plan as a flow of boxes for the preview: what is reused ([✓]), what runs ([▶]), what is skipped ([○]),
    from Rev parent_rev (kept as it is) to the new revision."""
    nxt = parent_rev + 1
    scope, classes = plan.get("scope"), list(plan.get("classes") or [])
    rules = ("run" if plan.get("recompile_rules") else "skip", "Recompile the rules")
    if scope == "join_only":
        steps = [("reused", f"Location and all {total_classes} element types kept"), rules,
                 ("run", "Python rebuild of the lines and rounding"), ("done", f"New Excel E-BOM (Rev {nxt})")]
    elif scope == "classes":
        names = ", ".join(plain_class(c) for c in classes) or "(none)"
        steps = [("reused", f"Location and {max(total_classes - len(classes), 0)} of {total_classes} element types "
                            f"kept"), rules, ("run", f"Re-run {names} with feedback"),
                 ("run" if plan.get("reconcile") else "skip", "Auto cross-check (reconcile)"),
                 ("run", f"Rebuild E-BOM (Rev {nxt})")]
    elif scope == "location":
        steps = [("reused", f"All {total_classes} element types kept"), rules,
                 ("run", "Re-run floor & block placement (location) with feedback"),
                 ("run", f"Re-map elements & rebuild E-BOM (Rev {nxt})")]
    elif scope == "full":
        steps = [("run", f"Fresh full takeoff (Rev {nxt})"), ("run", "Step 0: template and rules"),
                 ("run", "Floor & block placement (location)"), ("run", f"All {total_classes} element types"),
                 ("run", "Cross-check (reconcile, relocate)"), ("run", f"Build E-BOM (Rev {nxt})")]
    else:
        raise ValueError(f"unknown scope {scope!r}")
    marks = {"reused": "[✓] REUSED  ", "run": "[▶] WILL RUN", "skip": "[○] SKIPPED ", "done": "[✓] RESULT  "}
    rows = [f"{marks[k]}  {text}" for k, text in steps]
    w = max(len(r) for r in rows)
    edge, mid = "+" + "-" * (w + 2) + "+", " " * (w // 2 + 2)
    out = [f"Rev {parent_rev}  ──►  Rev {nxt}   (a copy: Rev {parent_rev} remains untouched)", ""]
    for i, r in enumerate(rows):
        if i:
            out += [mid + "|", mid + "v"]
        out += [edge, f"| {r.ljust(w)} |", edge]
    return "\n".join(out)
