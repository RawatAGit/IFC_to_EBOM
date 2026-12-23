"""MEP takeoff harness (2026-10-18): location once per building, then one agent per IFC class, then a Python join.

usage: python -m ifc_lca.mep.run PROJECT [--stage all|prepare|location|classes|reconcile|relocate|join] [--tag NAME]
           [--parallel N (8)]
           [--classes IfcA IfcB ...] [--max-turns N (350)] [--wall-min N]
           [--resume] [--feedback-file PATH] [--reconcile-after] [--recompile-rules]

--resume (with --stage all) runs only what inspect_run() finds unfinished; unfinished agent folders go to _failed/.
--stage location / classes on an existing run is a targeted rerun: each finished earlier result goes to
_wave<n>/location or _wave<n>/classes/<class>, the new agent gets it and the person's --feedback-file as its note, and
an agent that does not submit gets the earlier result back (exit non-zero). --reconcile-after adds reconcile and
relocate after --stage classes; --recompile-rules compiles the rules again (dynamic_rules) at any stage.

The model comes from EI_PROVIDER (ifc_lca/config/providers.yaml). Each agent works in a persistent sandboxed Python
session (kernel.py) with the building facts `o` and the project pack, and finishes with submit(check_id, review,
report sections); submit needs a check with 0 problems.

  1. location  one agent per building (BRIEF_location.md): storey roles + rules element -> template block.
  2. classes   one agent per placed IFC class (BRIEF_class.md), reading the location result: scope, designation,
               quantity per element, and derived lines for items a stated convention needs.
  3. reconcile one second look per class with a cross-class fact of the join (peer_findings): a scope rule another
               class applies differently, a line billed from more than one source.
  4. relocate  (2026-10-21) a second location step with the class agents' block moves as input: the location step
               owns the block, so a move it takes into its rules applies to every class. The earlier location is
               kept in _wave<n>/location.
  5. join      Python: building lines on each element's final block (the current location step's block for a class
               that worked from an earlier one), stick rounding from the project pack, review list (coverings billed
               on another block than what they cover among it), filled workbooks.

When the project pack names an architectural model (rooms_model), its room, cell, wall and slab columns (rooms.py,
arch.py; positions = the centres of the MEP elements' shapes) are built here before any agent starts and join o.table
in every agent's session; each finished location step gets storey pictures in location/final/plans.

The agent loop, sandbox, budgets, context trimming and model calls are the class-scout harness's
(ifc_lca/scout/scout.py); only the kernel, the briefs, the submit gate and the report differ.

Step 0 (2026-11-30, runtime_setup.py, stages all and location): a pack with template_mode auto / from_instructions
gets the run's own block template, and a pack with dynamic_rules its rules compiled into runtime parameters; both are
files of the run folder (generated_template.json, compiled_rules.json) that every stage and agent reads.

Writes runs/mep_harness/<project>/<tag>/{location, classes/<IfcClass>, join}/.
"""

from __future__ import annotations

import argparse
import copy
import json
import queue
import resource
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ifc_lca.mep import lines
from ifc_lca.base.providers import over_budget
from ifc_lca.mep.project import COMPILED_RULES, GENERATED_TEMPLATE, load
from ifc_lca.scout import scout as sc

HERE = Path(__file__).resolve().parent
OUT = sc.REPO / "runs" / "mep_harness"
# inputs the agents must not see: the expert workbooks, the evaluator, earlier MEP prototypes' rules and
# the raw vocabulary (the pack holds the agents' copy)
HIDDEN = ("data/mep", "ifc_lca/mep/eval", "ifc_lca/mep/BRIEF.md")
HIDDEN_GLOBS = ("ifc_lca/mep/vocabulary_*.yaml", "ifc_lca/mep/rules_*.yaml")
SECTIONS = ("result", "how_worked", "decisions", "checks", "unsure", "would_help")
GRACE = 5  # turns after the budget for an agent with no check of 0 problems yet (submit needs one)
PACE_FROM = 0.5  # from this share of the turn budget on, python results say when no check has 0 problems yet
SECTION_TITLES = {"result": "Result", "how_worked": "How I worked", "decisions": "Decisions", "checks": "Checks",
                  "unsure": "Unsure", "would_help": "What would help"}
VMEM_KB = 6_000_000
FACTS_NOTE_PLAN = ("For the location agent and every class agent, in your own words and shape: how this model draws "
                   "rooms, walls, openings, floors and storeys, how far your areas hold per storey and where, and what "
                   "an agent placing elements in them should be careful about.")
FACTS_NOTE = ("For the class agents and a reviewer, in your own words and shape: how far the building facts you used "
              "can be trusted on this building and where (start from o.quality_text() when there is an architectural "
              "model, add what you measured yourself: storeys, positions, systems, cells, labels), which facts your "
              "rules lean on, and where an agent working from your blocks should be careful.")


def unpack_inline_fields(args: dict, keys: set[str]) -> dict:
    """Recover fields a model wrote inside another field's text (``...</a>\n<parameter name="b">v</b>`` or
    ``<b>v</b>``): each marker of a known field name starts that field; closing tags are dropped; values that are
    JSON lists or objects are parsed. Fields given properly are never overwritten."""
    pat = re.compile(r'<parameter name="(\w+)">|<(%s)>' % "|".join(map(re.escape, keys)))
    out = dict(args)
    for k, v in args.items():
        if not isinstance(v, str) or not pat.search(v):
            continue
        marks = list(pat.finditer(v))
        out[k] = _strip_close(v[:marks[0].start()], k)
        for m, nxt in zip(marks, marks[1:] + [None]):
            name = m.group(1) or m.group(2)
            val = _strip_close(v[m.end():nxt.start() if nxt else len(v)], name)
            if name not in keys:
                continue
            if name in args and not (isinstance(args[name], str) and pat.search(args[name])) and args[name] not in ("", [], None):
                continue
            if val[:1] in "[{":
                try:
                    val = json.loads(val)
                except ValueError:
                    pass
            out[name] = val
    return out


def _strip_close(text: str, name: str) -> str:
    """The text up to the field's own closing tag (anything after it is stray markup)."""
    m = re.search(r"</%s>|</parameter>" % re.escape(name), text)
    return (text[:m.start()] if m else text).strip()


def tools(stage: str, relocating: bool = False) -> list[dict]:
    pre = {"location": "o (building facts), project (the pack), check(report), empty_facts(check_id=None), "
                       "disagreement(check_id=None, by=None), pd, np, json, math, Counter",
           "plan": "o (plan facts: o.elements, o.storeys, o.spaces, o.mesh, o.section, o.footprint), check(recipe), "
                   "cells(check_id=None), open_room(level, space_name, check_id=None), pd, np, json, math, Counter"}.get(
        stage, "c (your class's rows), members, loc (location step), o (building facts), project (the pack), "
               "project.catalogue (the contractor's names), check(table, derived=None, off_catalogue=None, scope=None), pd, np, json, "
               "math, Counter")
    return [
        {"type": "function", "function": {
            "name": "python",
            "description": (f"Run Python code in your persistent session (variables persist between calls). "
                            f"Preloaded: {pre}. Print what you want to see; a final bare expression is shown too. "
                            f"Long output is clipped (head and tail); the full text of cell n remains in _out[n]."),
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
        {"type": "function", "function": {
            "name": "submit",
            "description": ("Hand in your work and finish. check_id: your final check run with 0 problems. review: "
                            "what a person must look at. The other fields are your written report (see the brief)."),
            "parameters": {"type": "object", "properties": {
                "check_id": {"type": "integer"},
                "review": {"type": "array", "items": {"type": "object", "properties": {
                    "where": {"type": "string"}, "members": {"type": "integer"},
                    "kind": {"type": "string", "enum": list(sc.REVIEW_KINDS)},
                    "what": {"type": "string"}}, "required": ["where", "members", "kind", "what"]}},
                **({"empty_blocks": {"type": "array", "items": {"type": "object", "properties": {
                    "block": {"type": "string"}, "reason": {"type": "string"}}, "required": ["block", "reason"]},
                    "description": "every fillable template block your check leaves with no element, and why"},
                    "facts_note": {"type": "string", "description": FACTS_NOTE}}
                   if stage == "location" else {}),
                **({"moves": {"type": "array", "items": {"type": "object", "properties": {
                    "from_block": {"type": "string"}, "to_block": {"type": "string"},
                    "decision": {"type": "string", "enum": ["taken", "kept", "partly"]}, "why": {"type": "string"}},
                    "required": ["from_block", "to_block", "decision", "why"]},
                    "description": "every move group of the second look (at least 3 elements): taken into your "
                                   "rules, kept on your block, or partly, and why"}} if relocating else {}),
                **({"facts_note": {"type": "string", "description": FACTS_NOTE_PLAN}} if stage == "plan" else {}),
                **({} if stage in ("location", "plan") else {"statements": {"type": "array", "items": {"type": "object", "properties": {
                    "id": {"type": "string"}, "rule_ids": {"type": "array", "items": {"type": "string"}},
                    "note": {"type": "string"}}, "required": ["id", "rule_ids", "note"]},
                    "description": "every statement of the first message: the rules of your check that apply it "
                                   "(the rule values of your rows or a convention of your derived lines), or [] and "
                                   "a note why it does not concern your class"}}),
                **{s: {"type": "string"} for s in SECTIONS}},
                "required": ["check_id", "review",
                             *({"location": ["empty_blocks", "facts_note"], "plan": ["facts_note"]}.get(
                                 stage, ["statements"])),
                             *(["moves"] if relocating else []),
                             *SECTIONS]}}},
    ]


def system_prompt(stage: str) -> str:
    import inspect

    from ifc_lca.mep import location

    brief = (HERE / f"BRIEF_{stage}.md").read_text()
    if stage == "plan":
        from ifc_lca.mep import plan

        src = "\n\n".join(inspect.getsource(getattr(plan, n)) for n in ("Select", "Level", "Skip", "PlanRecipe"))
        src = inspect.getsource(location.Condition) + "\n\n" + src
        brief += "\n\n## The contract (source)\n\n```python\n" + src + "```\n"
    if stage == "location":
        src = "\n\n".join(inspect.getsource(getattr(location, n))
                          for n in ("Condition", "StoreyRole", "Rule", "LocationReport"))
        brief += "\n\n## The contract (source)\n\n```python\n" + src + "```\n"
    return brief


class MepKernel(sc.Kernel):
    def __init__(self, cmd_args: list[str], workdir: Path, ro_binds: list[Path]):
        super().__init__("-", "-", workdir, reader_fn=None)
        self.cmd_args, self.ro_binds, self.vmem_kb = cmd_args, ro_binds, VMEM_KB

    def scope_args(self) -> list[str]:
        """More of the sandbox's view to take away (session.py)."""
        return []

    def start(self) -> None:
        self.restarts += 1
        limit = self.vmem_kb * 1024
        box = sc.sandbox_args(self.workdir)[:-1]
        for h in HIDDEN:
            p = sc.REPO / h
            box += ["--tmpfs", str(p)] if p.is_dir() else ["--ro-bind", "/dev/null", str(p)] if p.exists() else []
        for p in sorted(q for g in HIDDEN_GLOBS for q in sc.REPO.glob(g)):
            box += ["--ro-bind", "/dev/null", str(p)]
        for p in self.ro_binds:
            box += ["--ro-bind", str(p), str(p)]
        box += self.scope_args()
        box += sc.interpreter_binds()  # after every hide, so the Python running the kernel remains visible
        cmd = box + ["--", sys.executable, "-m", "ifc_lca.mep.kernel", *self.cmd_args]
        err = (self.workdir / "kernel_stderr.log").open("a")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                                     encoding="utf-8", env=sc.kernel_env(), bufsize=1,
                                     preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit)))
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()
        msg = self._next(sc.LOAD_TIMEOUT_S)
        if msg is None or msg.get("op") != "ready":
            self.stop()
            raise RuntimeError(f"kernel did not start: {msg}")
        self.load_s, self.n_members = msg["load_s"], msg["n_members"]


class MepAgent(sc.Scout):
    IDLE_NOTE = "[harness] Continue with the python tool, or call submit when your final check has 0 problems."
    RELAXED_FINISH = True  # MEP keeps its relaxed end-of-budget check (outside the 2026-10-24 LCA change)
    CONSULT = False  # no consult tool for the MEP agents

    def __init__(self, project: str, stage: str, run_dir: Path, ifc_class: str | None, max_turns: int,
                 wall_min: float, peer_note: str = "", feedback: str = ""):
        self.project = load(project)
        self.project.apply_runtime_overrides(run_dir)
        self.stage, self.building, self.ifc_class = stage, self.project.model, ifc_class or "location"
        self.run_dir = run_dir
        self.dir = run_dir / "location" if stage == "location" else run_dir / "classes" / ifc_class
        self.dir.mkdir(parents=True, exist_ok=True)
        self.first_check = len(list((self.dir / "checks").glob("check_*")))  # older ones are not this run's work
        self.max_turns, self.wall_s, self.max_cost = max_turns, wall_min * 60, None
        self.messages, self.masked, self.calls, self.notes = [], set(), [], []
        self.cells, self.status, self.submitted = 0, "running", None
        self.streak, self.last_shape = 0, None
        self.forced_choice_ok, self.finishing = True, False
        self.confirmed: set[int] = set()  # class checks that bill nothing, submitted once already
        self.peer_note = peer_note  # reconcile round: what the other class agents decided (facts)
        self.feedback = feedback  # targeted rerun: a person's feedback on an earlier result (feedback_note)
        self.tools = tools(stage, relocating=stage == "location" and bool(peer_note))

    # -- submit
    def _check(self, check_id) -> tuple[dict | None, str | None]:
        try:
            check_id = int(check_id)
        except (TypeError, ValueError):
            return None, "check_id must be the integer check_id of a check() run."
        if check_id <= getattr(self, "first_check", 0):
            return None, f"check {check_id} is from an earlier run; run check() on your table."
        path = self.dir / "checks" / f"check_{check_id:02d}" / "check.json"
        if not path.exists():
            return None, f"there is no check run {check_id}."
        return json.loads(path.read_text()), None

    def _peer_refusal(self, res: dict) -> str | None:
        """The class's table against the other classes of the run (the sandbox cannot see them, the submit can)."""
        from ifc_lca.mep.facts import covers, element_table

        d = self.dir / "checks" / f"check_{res['check_id']:02d}"
        peer = lines.peer_problems(self.project, self.dir, pd.read_csv(d / "elements.csv", keep_default_na=False),
                                   element_table(self.project.model), covers(self.project.model))
        if peer:
            return f"check {res['check_id']} does not fit the other classes of this run: {peer[:4]}. Fix and check again."

    def check_submit(self, args: dict, forced: bool) -> str | None:
        keys = set(self.tools[1]["function"]["parameters"]["properties"])
        fixed = unpack_inline_fields(args, keys)
        if fixed != args:
            self.notes.append("submit fields recovered from inline markup")
            args = fixed
        res, err = self._check(args.get("check_id"))
        if err:
            return err
        if not res.get("ok") and not forced:
            return f"check {res['check_id']} has {len(res['problems'])} problems, e.g. {res['problems'][:3]}. Fix them."
        if not res.get("ok"):
            return f"check {res['check_id']} has problems; only a check with 0 problems can be handed in."
        if self.stage == "class" and not forced:
            peer = self._peer_refusal(res)
            if peer:
                return peer
        if self._places_nothing(res) and (self.stage == "location" or (res["check_id"] not in self.confirmed
                                                                         and not forced)):
            if self.stage == "location":
                return (f"check {res['check_id']} places no element: every element is in review. Hand in a check of "
                        f"the rules your report describes.")
            self.confirmed.add(res["check_id"])
            return (f"check {res['check_id']} bills nothing while {res['outcomes'].get('review')} elements wait in "
                    f"review. Review is for what the evidence does not settle, not for unfinished work. If this is "
                    f"your finished judgement, call submit again with the same check.")
        if not forced:
            given = {str(it.get("block")) for it in args.get("empty_blocks") or []
                     if isinstance(it, dict) and str(it.get("reason", "")).strip()}
            left = [b for b in res.get("template_blocks_with_no_element", []) if b not in given]
            ids = {i for i, _ in self.project.statements()} if self.stage != "location" else set()
            rules = set(res.get("per_rule", {})) | set(res.get("conventions") or [])
            ans = {str(it.get("id")): it for it in args.get("statements") or [] if isinstance(it, dict)}
            unanswered = sorted(ids - set(ans))
            bad = sorted(i for i, it in ans.items() if i in ids and not (
                (it.get("rule_ids") and set(map(str, it["rule_ids"])) <= rules)
                or (not it.get("rule_ids") and str(it.get("note", "")).strip())))
            if unanswered or bad:
                return (f"statements: {len(unanswered)} not answered (e.g. {unanswered[:8]}), {len(bad)} with rule_ids "
                        f"not in check {res['check_id']} or with neither rule_ids nor a note (e.g. {bad[:8]}).")
            if left:
                return (f"{len(left)} fillable template blocks have no element and no reason in empty_blocks: "
                        f"{left[:12]}. For each, say why the building has nothing there, or add a rule.")
            prop_path = self.dir / "proposals.csv"
            if self.stage == "location" and prop_path.exists():
                from ifc_lca.mep import location

                prop = pd.read_csv(prop_path, keep_default_na=False)
                loc = pd.read_csv(self.dir / "checks" / f"check_{res['check_id']:02d}" / "location.csv",
                                  index_col="token", keep_default_na=False)["block"]
                bad = location.move_answers(prop, loc, args.get("moves"))
                if bad:
                    return "moves: " + "; ".join(bad[:8]) + ". Answer every move group by what your check does."
            share = res.get("to_review", 0) / max(res.get("elements", 0), 1)
            if self.stage == "location" and share > 0.5 and res["check_id"] not in self.confirmed:
                self.confirmed.add(res["check_id"])
                return (f"check {res['check_id']} leaves {share:.0%} of the elements in review. Review is for what "
                        f"the evidence does not settle, not for unfinished work; the class agents and a person get "
                        f"every element you leave there. If this is your finished judgement, call submit again with "
                        f"the same check.")
        missing = [s for s in SECTIONS + (("facts_note",) if self.stage == "location" else ())
                   if not str(args.get(s, "")).strip()]
        if missing and not forced:
            return f"empty report sections: {missing}."
        review = args.get("review") if isinstance(args.get("review"), list) else []
        bad = [i for i, it in enumerate(review) if not isinstance(it, dict) or it.get("kind") not in sc.REVIEW_KINDS
               or not isinstance(it.get("members"), int) or not str(it.get("what", "")).strip()]
        if bad and not forced:
            return f"review items {bad[:5]}: each needs where, members (integer), kind {list(sc.REVIEW_KINDS)}, what."
        self.write_final(res, args)
        return None

    def _places_nothing(self, res: dict) -> bool:
        """A check that settles nothing it could: a location check with every element in review, or a class check
        that bills nothing while elements wait in review (unfinished work, not review)."""
        if self.stage == "location":
            return res.get("elements", 0) > 0 and res.get("to_review") == res["elements"]
        out = res.get("outcomes") or {}
        return not out.get("bill") and bool(out.get("review"))

    def write_final(self, res: dict, args: dict) -> None:
        src = self.dir / "checks" / f"check_{res['check_id']:02d}"
        final = self.dir / "final"
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(src, final)
        review = [it for it in (args.get("review") or []) if isinstance(it, dict)]
        title = "location" if self.stage == "location" else self.ifc_class
        lines_ = [f"### {self.project.name} / {title}", "",
                  f"Final check {res['check_id']} ({len(res.get('problems', []))} problems).", "", "```",
                  json.dumps({k: v for k, v in res.items() if k not in ("per_rule", "per_block")}, ensure_ascii=False,
                             indent=1, default=str)[:6000], "```", ""]
        for i, s in enumerate(SECTIONS, 1):
            lines_ += [f"{i}. **{SECTION_TITLES[s]}**", "", str(args.get(s, "")).strip() or "(empty)", ""]
        if self.stage == "location":
            note = str(args.get("facts_note", "")).strip() or "(empty)"
            lines_ += ["**How far the facts hold (for the class agents)**", "", note, ""]
            (final / "facts_note.md").write_text(note + "\n", encoding="utf-8")
        lines_ += ["7. **Effort** (harness)", "", self.effort_text(), "", "8. **Review items**", ""]
        if review:
            lines_ += ["| where | members | kind | what |", "|---|---|---|---|"]
            lines_ += [f"| {it.get('where')} | {it.get('members')} | {it.get('kind')} | "
                       f"{str(it.get('what', '')).replace('|', '/').replace(chr(10), ' ')} |" for it in review]
        else:
            lines_.append("(none)")
        empty = [it for it in (args.get("empty_blocks") or []) if isinstance(it, dict)]
        if empty:
            lines_ += ["", "9. **Empty template blocks**", "", "| block | reason |", "|---|---|"]
            lines_ += [f"| {it.get('block')} | {str(it.get('reason', '')).replace('|', '/').replace(chr(10), ' ')} |"
                       for it in empty]
        mv = [it for it in (args.get("moves") or []) if isinstance(it, dict)]
        if mv:
            lines_ += ["", "11. **Class agents' moves (second look)**", "", "| from | to | decision | why |",
                       "|---|---|---|---|"]
            lines_ += [f"| {it.get('from_block')} | {it.get('to_block')} | {it.get('decision')} | "
                       f"{str(it.get('why', '')).replace('|', '/').replace(chr(10), ' ')} |" for it in mv]
        traced = [it for it in (args.get("statements") or []) if isinstance(it, dict)]
        if traced:
            lines_ += ["", "10. **Statements and the rules that apply them**", "", "| id | rule_ids | note |",
                       "|---|---|---|"]
            lines_ += [f"| {it.get('id')} | {', '.join(map(str, it.get('rule_ids') or [])) or '—'} | "
                       f"{str(it.get('note', '')).replace('|', '/').replace(chr(10), ' ')} |" for it in traced]
        (self.dir / "REPORT.md").write_text("\n".join(lines_) + "\n", encoding="utf-8")
        (self.dir / "review.json").write_text(json.dumps({"review": review}, ensure_ascii=False, indent=1))
        self.submitted = {"check_id": res["check_id"]}

    def effort_text(self) -> str:
        t = self.totals()
        return (f"{len(self.calls)} model turns, {self.cells} python cells, {len(self._checks())} check runs, "
                f"{(time.time() - self.t0) / 60:.1f} min; prompt {t['prompt']:,} tokens ({t['cache_hit']:,} cached), "
                f"output {t['completion']:,}; ${t['cost_usd']:.3f}.")

    def _checks(self) -> list[dict]:
        root = self.dir / "checks"
        return [json.loads((p / "check.json").read_text()) for p in sorted(root.glob("check_*"))
                if (p / "check.json").exists() and int(p.name.split("_")[1]) > getattr(self, "first_check", 0)
                ] if root.exists() else []

    def _clean_checks(self) -> list[dict]:
        return [c for c in self._checks() if c.get("ok") and not (self.stage == "location" and self._places_nothing(c))]

    def run_python(self, code: str) -> str:
        out = super().run_python(code)
        if len(self.calls) >= PACE_FROM * self.max_turns and not self.finishing and not self._clean_checks():
            out += f"\n[harness] turn {len(self.calls)} of {self.max_turns}: no check with 0 problems yet."
        return out

    def force_finish(self) -> None:
        ok = self._clean_checks()
        note = f" Your latest check with 0 problems is {ok[-1]['check_id']}." if ok else " No check has 0 problems yet."
        self.add({"role": "user", "content": "[harness] Your budget is used up. Call submit now with the check_id of "
                                             "your latest check with 0 problems and your written report." + note})
        self.finishing = True
        for _ in range(3):
            for choice in ({"type": "function", "function": {"name": "submit"}}, "required", "auto"):
                if choice != "auto" and not self.forced_choice_ok:
                    continue
                try:  # thinking-mode providers reject a named or required tool_choice
                    self.turn([self.tools[1]], choice)
                    break
                except Exception as exc:  # noqa: BLE001 - try the next tool_choice
                    self.notes.append(f"forced submit with tool_choice={choice!r} failed: {type(exc).__name__}: {exc}"[:300])
                    if choice != "auto" and "tool_choice" in str(exc):
                        self.forced_choice_ok = False
            if self.submitted:
                return
        ok = self._clean_checks()
        if ok:
            self.write_final(ok[-1], {s: "(not written: the agent did not submit before its budget ran out)"
                                      for s in SECTIONS})
            self.submitted["salvaged"] = True
            self.notes.append(f"salvaged check {ok[-1]['check_id']} without a written report")

    def kernel_spec(self) -> tuple[list[str], list[Path]]:
        """Kernel arguments and the extra read-only folders of this agent's sandbox. The run's own template and
        compiled rules are copied into the agent's folder (the sandbox does not show the run folder)."""
        for f in (GENERATED_TEMPLATE, COMPILED_RULES):
            if (self.run_dir / f).exists():
                shutil.copy2(self.run_dir / f, self.dir / f)
        self.project.apply_runtime_overrides(self.dir)
        if self.stage == "location":
            return ["location", self.project.dir.name, str(self.dir)], []
        loc = self.run_dir / "location" / "final"
        self.location_sha1 = lines.file_sha(loc / "location.csv")
        return ["class", self.project.dir.name, str(self.dir), self.ifc_class, str(loc)], [self.run_dir / "location"]

    # -- loop
    def first_message(self) -> str:
        p = self.project
        head = (f"Project **{p.name}** (model `{p.model}`): {len(p.blocks)} template blocks in {len(p.tabs)} tabs. "
                f"Tabs this run leaves empty: {sorted(p.not_filled) or 'none'}.\n\nInputs (read them):\n"
                f"{p.inputs_text()}\n\n")
        if self.stage == "location":
            q = quality_note(p)
            fb = f"\n\n{self.feedback}" if getattr(self, "feedback", "") else ""
            return head + f"The building facts `o` are loaded ({self.kernel.n_members:,} placed elements)." + (
                f"\n\nHow far the architectural facts hold on this building (o.quality_text(); numbers in "
                f"o.quality; Python measured them and changed nothing):\n{q}" if q else "") + (
                f"\n\n{self.peer_note}{fb}\n\nBegin." if self.peer_note or fb else " Begin.")
        st = "\n".join(f"- {i}: {t[:140]}{'…' if len(t) > 140 else ''}" for i, t in p.statements())
        head += (f"Statements of the inputs (at submit, give for each the rules of your check that apply it, or a "
                 f"note why it does not concern your class):\n{st}\n\n")
        peer = (f"\n\nA second look: an earlier run of your class was compared with the other class agents of "
                f"this building.\n{self.peer_note}\nDecide again from the data. Where you keep your earlier result, say "
                f"in your report why.") if self.peer_note else ""
        fn = self.run_dir / "location" / "final" / "facts_note.md"
        facts = (f"\n\nThe location step's note on how far the building facts hold:\n{fn.read_text()[:3000].strip()}"
                 if fn.exists() else "")
        fb = f"\n\n{self.feedback}" if getattr(self, "feedback", "") else ""
        return head + (f"Your class: **{self.ifc_class}** ({self.kernel.n_members:,} elements). The location step's "
                       f"result is loaded as `loc`; its report is `{self.run_dir / 'location' / 'REPORT.md'}`."
                       f"{facts}{peer}{fb} Begin.")

    def run(self) -> dict:
        self.t0 = time.time()
        self.idle = 0
        self.chat = None
        name = self.project.name.split(",")[0] if self.project else self.building
        args, binds = self.kernel_spec()
        self.kernel = MepKernel(args, self.dir, binds)
        try:
            self.kernel.start()
            self.chat = sc.Chat()
            self.add({"role": "system", "content": system_prompt(self.stage)})
            self.add({"role": "user", "content": self.first_message()})
            warned = False
            while not self.submitted:
                left = self.max_turns - len(self.calls)
                last_prompt = self.calls[-1]["prompt"] if self.calls else 0
                if (left <= 0 or time.time() - self.t0 > self.wall_s or self.idle >= 3
                        or self.streak >= sc.STUCK_STOP or last_prompt > sc.CTX_HARD or over_budget()):
                    self.notes.append(f"budget stop: turns={len(self.calls)} idle={self.idle} streak={self.streak} "
                                      f"prompt={last_prompt:,} wall={(time.time() - self.t0) / 60:.1f} min")
                    if not self._clean_checks() and left <= 0:  # a submit needs a clean check: a short grace
                        self.notes.append(f"grace: {GRACE} turns to reach a check with 0 problems")
                        self.add({"role": "user", "content": f"[harness] Your budget is used up and no check has 0 "
                                                             f"problems yet. You have {GRACE} turns: run check(...) "
                                                             f"on your rows, fix its problems, then call submit."})
                        for _ in range(GRACE):
                            self.turn(self.tools)
                            if self.submitted:
                                break
                    if not self.submitted:
                        self.force_finish()
                    break
                used = len(self.calls)
                if used == 40 and not self._checks():
                    self.add({"role": "user", "content": "[harness] 40 turns used and no check yet. Draft your "
                                                         "rules now and run check(...): what each rule catches is "
                                                         "also a view of the data, and you keep exploring from "
                                                         "there."})
                for share in (0.5, 0.8):
                    if used == int(self.max_turns * share):
                        self.add({"role": "user", "content": f"[harness] {left} of {self.max_turns} turns left."})
                if left <= 10 and not warned:
                    warned = True
                    self.add({"role": "user", "content": f"[harness] {left} turns left. Run check(...) until it has "
                                                         f"0 problems and call submit."})
                self.turn(self.tools)
            self.status = ("salvaged_no_submit" if self.submitted and self.submitted.get("salvaged")
                           else "submitted" if self.submitted else "no_submit")
        except Exception as exc:  # noqa: BLE001 - recorded in run_meta
            self.status = f"error: {type(exc).__name__}: {exc}"[:500]
        finally:
            self.kernel.stop()
        meta = {"project": name, "stage": self.stage, "ifc_class": self.ifc_class, "status": self.status,
                "submitted": self.submitted, "provider": self.chat.row.name if self.chat else None,
                "model": self.chat.row.model if self.chat else None, "turns": len(self.calls), "cells": self.cells,
                "checks": len(self._checks()), "wall_s": round(time.time() - self.t0, 1),
                "kernel_load_s": self.kernel.load_s, "kernel_restarts": max(self.kernel.restarts, 0),
                "max_prompt": max((c["prompt"] for c in self.calls), default=0), "trimmed_outputs": len(self.masked),
                "notes": self.notes, "location_sha1": getattr(self, "location_sha1", None), **self.totals()}
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps({k: meta[k] for k in ("stage", "ifc_class", "status", "turns", "checks", "wall_s",
                                                "cost_usd")}), flush=True)
        return meta


def peer_findings(project, run_dir: Path) -> tuple[dict[str, list[str]], dict[str, dict[str, pd.DataFrame]]]:
    """The join's cross-class facts per class to look at again: scope rules another class applies differently
    (to the billing class), lines billed from more than one source (to every class on the line). A covering billed
    on another block than what it covers is not among them: the location step decides it (rule block
    'covered_element'), and the join lists the rest for review.
    Returns {class: [note lines]} and {class: {file name: rows}} (the rows behind the notes, written into the class's
    folder)."""
    from ifc_lca.mep.facts import element_table

    dirs = [run_dir / "classes" / c for c in classes_of(project)]
    outcomes = lines.class_outcomes(dirs)
    notes: dict[str, list[str]] = {}
    files: dict[str, dict[str, pd.DataFrame]] = {}
    by: dict[str, dict[str, list[dict]]] = {}
    for it in lines.scope_contradictions(element_table(project.model), outcomes):
        by.setdefault(it["billing_class"], {}).setdefault(it["where"], []).append(it)
    for cls, ws in by.items():
        notes.setdefault(cls, []).extend(
            f"- elements with `{w}`: excluded by " + "; ".join(
                f"{i['excluding_class']} (rule {i['rule']!r}, {i['excluded']} elements)" for i in its)
            + f". Your earlier run billed {its[0]['members']} elements with this value." for w, its in ws.items())
    sh = lines.shared_lines(lines.class_lines(dirs))
    for (blk, des, u), g in sh.groupby(["block", "designation", "unit"]):
        parts = "; ".join(f"{r.ifc_class} {r.source} {r.qty:g} {u}" for r in g.itertuples())
        for cls in set(g.ifc_class):
            files.setdefault(cls, {}).setdefault("peer_shared_lines.csv", pd.DataFrame())
            files[cls]["peer_shared_lines.csv"] = pd.concat([files[cls]["peer_shared_lines.csv"], g])
            notes.setdefault(cls, []).append(f"- `{des}` on {blk} is billed from more than one source: {parts}.")
    return notes, files


def reconcile(project, a, run_dir: Path) -> None:
    """One second look per class with a cross-class finding (peer_findings); the earlier result is kept in
    _wave<n>/classes/<class>. Writes reconcile_done.json when every second look has ended."""
    notes, files = peer_findings(project, run_dir)
    for cls in notes:
        old = run_dir / "classes" / cls
        old.rename(_next_wave(run_dir, f"classes/{cls}"))
        old.mkdir(parents=True)
        for name, rows in files.get(cls, {}).items():
            rows.to_csv(old / name, index=False)
    (run_dir / "reconcile.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(lambda c: over_budget() or MepAgent(a.project, "class", run_dir, c, a.max_turns, a.wall_min,
                                                        "\n".join(notes[c])).run(), list(notes)))
    (run_dir / "reconcile_done.json").write_text(json.dumps({"reconciled": list(notes), "ts": _ts()}, indent=1))


RELOCATE_NOTE = """A second look. The class agents worked from your earlier location step and billed {n} elements on
other blocks than yours (or chose a block where you left review). Every row is in `{dir}/proposals.csv` (token,
ifc_class, from_block, to_block, reason). Your earlier report is `{dir}/previous_report.json`; the columns you
registered with o.derive are registered again.

The location step owns the blocks: after this step every billed element is billed on the block your rules give it,
whatever its class agent chose. Where a move holds, write it
into your rules so it applies to every element it concerns, also elements of other classes that sit with the moved
ones. Where it does not, keep your block and say why. At submit, `moves` answers every group of 3 or more elements
(taken / kept / partly, and why); a stated rule of the inputs that you do not follow is a review item.

Moves (from -> to: elements by class; the most frequent reasons; elements of other classes near a moved one that
still sit on the from block):
{moves}"""


def relocate(project, a, run_dir: Path) -> None:
    """A second location step with the class agents' block moves as input (location.proposals). The earlier location
    is kept in _wave<n>/location; if the new step does not finish, the earlier one is put back. Writes
    relocate_done.json when the step has ended (also when there was nothing to move)."""
    from ifc_lca.mep import location
    from ifc_lca.mep.facts import Building, element_table

    done = run_dir / "relocate_done.json"
    b = lines.billed_elements(run_dir, [run_dir / "classes" / c for c in classes_of(project)])
    prop = location.proposals(b[~b.relocated.astype(bool)])
    if prop.empty:
        print("relocate: the class agents moved no element; the location step remains as it is")
        done.write_text(json.dumps({"moved": 0, "ts": _ts()}, indent=1))
        return
    old = run_dir / "location"
    keep = _next_wave(run_dir, "location")
    n = int(keep.parent.name.removeprefix("_wave"))
    seen = pd.read_csv(old / "final" / "location.csv", index_col="token", keep_default_na=False)["block"]
    lu = Building(project.model).units().get("LENGTHUNIT", {})
    unit_m = lu.get("prefix_factor", 1.0) if lu.get("name", "").endswith("METRE") else 1.0
    moves = location.proposal_note(prop, element_table(project.model), seen, unit_m,
                                   statements=dict(project.statements()))
    old.rename(keep)
    old.mkdir()
    prop.to_csv(old / "proposals.csv", index=False)
    shutil.copy(keep / "final" / "location.json", old / "previous_report.json")
    if (keep / "derived").exists():
        shutil.copytree(keep / "derived", old / "derived")
    note = RELOCATE_NOTE.format(n=len(prop), dir=old, moves=moves)
    (run_dir / f"relocate_{n}.md").write_text(note, encoding="utf-8")
    meta = MepAgent(a.project, "location", run_dir, None, a.max_turns, a.wall_min, note).run()
    if not meta["submitted"]:
        _restore(keep, old, run_dir, "relocate")
        print(f"relocate: the second location step did not finish ({meta['status']}); the earlier one is kept")
    else:
        draw_plans(project, run_dir / "location" / "final")
    done.write_text(json.dumps({"moved": len(prop), "taken": bool(meta["submitted"]), "ts": _ts()}, indent=1))


def quality_note(project) -> str:
    """arch.quality_text() of the pack's architectural model, when its facts are built."""
    if not project.cfg.get("rooms_model"):
        return ""
    from ifc_lca.mep import arch, rooms

    q = rooms.quality_path(sc.CACHE, project.model)
    txt = arch.quality_text(json.loads(q.read_text())) if q.exists() else ""
    rec = project.cfg.get("plan_recipe")
    note = (sc.REPO / rec).with_name("facts_note.md") if rec else None
    if note and note.exists():  # the plan agent chose the cells (ifc_lca/mep/plan.py); its own note on them
        txt += "\n\nThe plan agent's note on how this model draws rooms and how far its areas hold:\n" + note.read_text()
    return txt


def classes_of(project) -> list[str]:
    from ifc_lca.scout.kit import classes

    return list(classes(project.model))


def ensure_rooms(project) -> None:
    """Build the geometry columns before any agent starts (the sandbox does not show the input folders): the nearest
    flow segments (facts.ensure_near), the shape extents (facts.ensure_shape), the geometry engine's readings
    (facts.ensure_geometry) and the room columns of the pack's architectural model (rooms.py)."""
    from ifc_lca.mep import rooms
    from ifc_lca.mep.facts import Building, ensure_geometry, ensure_near, ensure_shape, source_ifc

    o = Building(project.model)
    lu = o.units().get("LENGTHUNIT", {})
    unit_m = lu.get("prefix_factor", 1.0) if lu.get("name", "").endswith("METRE") else 1.0
    print("nearest segment columns:", ensure_near(project.model, o.table, unit_m, source_ifc(project.model)),
          flush=True)
    print("shape extent columns:", ensure_shape(project.model, o.table, source_ifc(project.model)), flush=True)
    print("geometry columns:", ensure_geometry(project.model, o.table, source_ifc(project.model)), flush=True)
    if not project.cfg.get("rooms_model"):
        return
    print("room and wall columns:", rooms.ensure(project, o.table, unit_m, sc.CACHE, sc.REPO,
                                                 source_ifc(project.model)), flush=True)


def draw_plans(project, location_final: Path) -> None:
    """Storey pictures of a location step for people (arch.py), when the pack names an architectural model."""
    if not project.cfg.get("rooms_model"):
        return
    from ifc_lca.mep import arch
    from ifc_lca.mep.facts import Building

    lu = Building(project.model).units().get("LENGTHUNIT", {})
    unit_m = lu.get("prefix_factor", 1.0) if lu.get("name", "").endswith("METRE") else 1.0
    try:
        drawn = arch.draw_plans(project.model, sc.CACHE, location_final, unit_m)
        if drawn:
            print(f"plans: {len(drawn)} in {location_final / 'plans'}", flush=True)
        else:
            print("plans: none (no rooms found in the architectural model)", flush=True)
    except Exception as exc:  # noqa: BLE001 - pictures are for people; a failure must not stop the run
        print(f"plans not drawn: {type(exc).__name__}: {exc}", flush=True)


def stop_if_spent() -> None:
    if over_budget():
        sys.exit("the budget for runs is used up: stopped before the next agent stage")


def runtime_setup(project, run_dir: Path, force: bool = False) -> None:
    """Step 0: the run's own template (template_mode) and compiled rules (dynamic_rules), then both applied.
    ``force``: compile the rules again even when they have not changed (--recompile-rules)."""
    from ifc_lca.mep import runtime_setup as rs

    run_dir.mkdir(parents=True, exist_ok=True)
    t = rs.build_dynamic_template(project, run_dir)
    if t is not None:
        print(f"template of this run ({project.cfg.get('template_mode')}): "
              f"{sum(len(b) for tabs in t.values() for b in tabs.values())} blocks", flush=True)
    if project.cfg.get("dynamic_rules"):
        compile_step(project, run_dir, force)
    else:
        project.apply_runtime_overrides(run_dir)


def compile_step(project, run_dir: Path, force: bool = False) -> None:
    """The rules compiled for this run (runtime_setup.compile_rules: again when they changed or with ``force``) and
    applied; an earlier compile's parameters do not stay in memory (apply_compiled_rules adds to the pack's)."""
    from ifc_lca.mep import runtime_setup as rs

    cfg0 = copy.deepcopy(project.cfg)
    project.apply_runtime_overrides(run_dir)  # the run's template: the compiled tabs are checked against it
    res = rs.compile_rules(project, run_dir, force=force)
    print(f"compiled rules: {len(res['rounding_rules'])} rounding rules, not filled {res['not_filled']}, "
          f"connectors {'yes' if res['connectors'] else 'no'}; notes {len(res['notes'])}", flush=True)
    project.cfg.clear()
    project.cfg.update(cfg0)
    project.apply_runtime_overrides(run_dir)


# ---------------------------------------------------------------- resume and targeted reruns (2026-12-01)

DONE = ("submitted", "salvaged_no_submit")
FEEDBACK_LOCATION = """A person checked the E-BOM of an earlier run and asks for a change in where elements are billed:
{feedback}

The earlier location step is in your folder: previous_location.json (its rules and storey roles), previous_report.md
(its report){derived}. Keep what the feedback does not concern; change what it does, from the data and the stated
rules, and say in your report what you changed and why. What the feedback asks and the data do not support is a review
item."""
FEEDBACK_CLASS = """A person checked the E-BOM of an earlier run of your class and asks for a change:
{feedback}

The earlier result is in your folder: previous_elements.csv (one row per element: outcome, block, designation,
quantity) and previous_report.md (its report). Keep what the feedback does not concern; change what it does, from the
data and the stated rules, and say in your report what you changed and why. What the feedback asks and the data do not
support is a review item."""


def _ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _next_wave(run_dir: Path, rel: str) -> Path:
    """run_dir/_wave<n>/rel for the smallest n >= 1 not taken yet (its parent made): where an earlier result goes."""
    n = 1
    while (run_dir / f"_wave{n}" / rel).exists():
        n += 1
    path = run_dir / f"_wave{n}" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _archive_failed(path: Path, run_dir: Path, label: str) -> Path | None:
    """Move an unfinished or failed agent folder to run_dir/_failed/<label>_<time> (kept for debugging; its slot is
    free for a fresh agent). Returns where it went, None when there was nothing."""
    if not path.exists():
        return None
    dst = run_dir / "_failed" / f"{label}_{_ts()}"
    i = 2
    while dst.exists():
        dst, i = run_dir / "_failed" / f"{label}_{_ts()}_{i}", i + 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dst))
    return dst


def _restore(keep: Path, cur: Path, run_dir: Path, label: str) -> None:
    """Put an earlier result (keep, in _wave<n>) back in its slot; what is in the slot now goes to _failed."""
    _archive_failed(cur, run_dir, label)
    keep.rename(cur)


def _finished(d: Path, final_file: str) -> bool:
    """An agent folder whose final result exists and whose run ended with a submit (or a salvaged check)."""
    meta = d / "run_meta.json"
    if not ((d / "final" / final_file).exists() and meta.exists()):
        return False
    try:
        return json.loads(meta.read_text()).get("status") in DONE
    except ValueError:
        return False


def _latest_finished_wave(run_dir: Path, rel: str, final_file: str) -> Path | None:
    """The newest _wave<n>/rel that holds a finished result."""
    waves = sorted(run_dir.glob("_wave*"), key=lambda w: int(w.name[5:]) if w.name[5:].isdigit() else 0)
    return next((w / rel for w in reversed(waves) if _finished(w / rel, final_file)), None)


def inspect_run(project, run_dir: Path) -> dict:
    """What of a run is finished, from its files: location, class agents (done, pending, failed: started and not
    finished), reconcile, relocate, join."""
    try:
        total = classes_of(project)
    except Exception:  # noqa: BLE001 - the model is not converted (yet): no classes known
        total = []
    done = [c for c in total if _finished(run_dir / "classes" / c, "elements.csv")]
    pending = [c for c in total if c not in done]
    rec = run_dir / "reconcile.json"
    try:
        legacy = rec.exists() and all(c in done for c in json.loads(rec.read_text()))
    except ValueError:
        legacy = False
    return {"location_done": _finished(run_dir / "location", "location.csv"),
            "classes_total": total, "classes_done": done, "classes_pending": pending,
            "classes_failed": [c for c in pending if (run_dir / "classes" / c).exists()],
            "reconcile_done": (run_dir / "reconcile_done.json").exists() or legacy,
            "relocate_done": (run_dir / "relocate_done.json").exists(),
            "join_done": (run_dir / "join" / "summary.json").exists()}


def read_feedback(path: str | Path | None) -> dict:
    """{"default": text, "per_agent": {class or "location": text}} from a JSON file of that shape, or plain text."""
    if not path:
        return {"default": "", "per_agent": {}}
    text = Path(path).read_text(encoding="utf-8")
    try:
        d = json.loads(text)
    except ValueError:
        d = None
    if not isinstance(d, dict):
        return {"default": text.strip(), "per_agent": {}}
    per = d.get("per_agent") if isinstance(d.get("per_agent"), dict) else {}
    return {"default": str(d.get("default") or "").strip(),
            "per_agent": {str(k): str(v).strip() for k, v in per.items() if str(v or "").strip()}}


def feedback_for(fb: dict, agent: str) -> str:
    return fb["per_agent"].get(agent) or fb["default"]


def run_classes(a, run_dir: Path, todo: list[str], feedback: dict[str, str] | None = None) -> None:
    """The class agents of ``todo``, ``a.parallel`` at a time; ``feedback``: a note per class (targeted rerun)."""
    feedback = feedback or {}
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(lambda c: over_budget() or MepAgent(a.project, "class", run_dir, c, a.max_turns, a.wall_min,
                                                        feedback=feedback.get(c, "")).run(), todo))


def rerun_location(project, a, run_dir: Path, fb: dict) -> None:
    """The location step again. A finished earlier one goes to _wave<n>/location, with its location.json, report and
    derived columns copied in for the new agent and the person's feedback as its note (an unfinished one goes to
    _failed); if the new step does not submit, the earlier one is put back and the run stops (non-zero)."""
    cur, keep = run_dir / "location", None
    if not _finished(cur, "location.csv"):
        _archive_failed(cur, run_dir, "location")
    else:
        keep = _next_wave(run_dir, "location")
        cur.rename(keep)
        cur.mkdir()
        for src, name in ((keep / "final" / "location.json", "previous_location.json"),
                          (keep / "REPORT.md", "previous_report.md")):
            if src.exists():
                shutil.copy2(src, cur / name)
        if (keep / "derived").exists():
            shutil.copytree(keep / "derived", cur / "derived")
    text = feedback_for(fb, "location")
    note = FEEDBACK_LOCATION.format(feedback=text, derived=(", and the columns it registered with o.derive are "
                                                            "registered again") if (cur / "derived").exists() else ""
                                    ) if text and keep else ""
    stop_if_spent()
    meta = MepAgent(a.project, "location", run_dir, None, a.max_turns, a.wall_min, feedback=note).run()
    if not meta["submitted"]:
        if keep:
            _restore(keep, cur, run_dir, "location")
            sys.exit(f"location stage did not finish: {meta['status']}; the earlier location step is kept")
        sys.exit(f"location stage did not finish: {meta['status']}")
    draw_plans(project, cur / "final")


def rerun_classes(a, run_dir: Path, todo: list[str], fb: dict) -> list[str]:
    """The named class agents again. A finished earlier result goes to _wave<n>/classes/<class> (its elements and
    report copied in for the new agent, with the feedback for that class as its note), an unfinished one to _failed.
    A class whose new agent does not submit gets its earlier result back. Returns the classes that did not submit."""
    kept, notes = {}, {}
    for c in todo:
        cur = run_dir / "classes" / c
        if _finished(cur, "elements.csv"):
            kept[c] = _next_wave(run_dir, f"classes/{c}")
            cur.rename(kept[c])
            cur.mkdir()
            for src, name in ((kept[c] / "final" / "elements.csv", "previous_elements.csv"),
                              (kept[c] / "REPORT.md", "previous_report.md")):
                if src.exists():
                    shutil.copy2(src, cur / name)
            text = feedback_for(fb, c)
            notes[c] = FEEDBACK_CLASS.format(feedback=text) if text else ""
        else:
            _archive_failed(cur, run_dir, c)
    run_classes(a, run_dir, todo, notes)
    failed = [c for c in todo if not _finished(run_dir / "classes" / c, "elements.csv")]
    for c in failed:
        if c in kept:
            _restore(kept[c], run_dir / "classes" / c, run_dir, c)
    return failed


def resume(project, a, run_dir: Path) -> None:
    """--stage all --resume: only what is not finished yet. An earlier result in _wave<n> (a second look that did not
    finish) is put back first; unfinished agent folders go to _failed and their agents run again."""
    state = inspect_run(project, run_dir)
    if not state["location_done"] and (w := _latest_finished_wave(run_dir, "location", "location.csv")):
        _restore(w, run_dir / "location", run_dir, "location")
        print(f"[resume] location: the finished step of {w.parent.name} is put back", flush=True)
    for c in state["classes_pending"]:
        if w := _latest_finished_wave(run_dir, f"classes/{c}", "elements.csv"):
            _restore(w, run_dir / "classes" / c, run_dir, c)
            print(f"[resume] {c}: the finished result of {w.parent.parent.name} is put back", flush=True)
    state = inspect_run(project, run_dir)
    if state["location_done"]:
        print("[resume] location already done: skipping", flush=True)
    else:
        _archive_failed(run_dir / "location", run_dir, "location")
        stop_if_spent()
        meta = MepAgent(a.project, "location", run_dir, None, a.max_turns, a.wall_min).run()
        if not meta["submitted"]:
            sys.exit(f"location stage did not finish: {meta['status']}")
        draw_plans(project, run_dir / "location" / "final")
    todo = [c for c in (a.classes or classes_of(project)) if c not in state["classes_done"]]
    if todo:
        print(f"[resume] class agents to run: {todo}", flush=True)
        for c in todo:
            _archive_failed(run_dir / "classes" / c, run_dir, c)
        stop_if_spent()
        run_classes(a, run_dir, todo)
    else:
        print("[resume] all class agents already done", flush=True)
    if todo or not state["reconcile_done"]:
        stop_if_spent()
        reconcile(project, a, run_dir)
    else:
        print("[resume] reconcile already done: skipping", flush=True)
    if not state["relocate_done"]:
        stop_if_spent()
        relocate(project, a, run_dir)
    else:
        print("[resume] relocate already done: skipping", flush=True)


def join_stage(project, run_dir: Path) -> dict:
    """Python: the building lines of the run (lines.join) with the model's element facts and geometry."""
    from ifc_lca.mep.facts import covers, element_table, geometry_path

    jp, gp = geometry_path(project.model, "joints"), geometry_path(project.model)
    res = lines.join(project, run_dir / "location", [run_dir / "classes" / c for c in classes_of(project)],
                     run_dir / "join", element_table(project.model), covers(project.model),
                     *([pd.read_parquet(jp), pd.read_parquet(gp)] if jp.exists() and gp.exists() else []))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--stage", default="all", choices=["all", "prepare", "location", "classes", "reconcile", "relocate",
                                                     "join"])
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--classes", nargs="*", default=None)
    ap.add_argument("--max-turns", type=int, default=350)
    ap.add_argument("--wall-min", type=float, default=60)
    ap.add_argument("--resume", action="store_true",
                    help="with --stage all: run only what is not finished (inspect_run)")
    ap.add_argument("--feedback-file", default=None,
                    help='with --stage location / classes: {"default": text, "per_agent": {agent: text}} or plain text')
    ap.add_argument("--reconcile-after", action="store_true",
                    help="with --stage classes: reconcile and relocate after the class agents")
    ap.add_argument("--recompile-rules", action="store_true",
                    help="compile the rules again (dynamic_rules) even when they have not changed")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    if a.resume and a.stage != "all":
        sys.exit("--resume goes with --stage all")
    project = load(a.project)
    run_dir = OUT / a.project / a.tag
    if a.stage != "join":
        ensure_rooms(project)
    if a.stage in ("all", "location"):
        runtime_setup(project, run_dir, force=a.recompile_rules)
    elif a.recompile_rules and project.cfg.get("dynamic_rules"):
        compile_step(project, run_dir, force=True)
    project.apply_runtime_overrides(run_dir)  # an earlier Step 0 of this run, for the later stages
    fb = read_feedback(a.feedback_file)
    if a.resume:
        resume(project, a, run_dir)
        join_stage(project, run_dir)
        return
    if a.stage == "all":
        stop_if_spent()
        meta = MepAgent(a.project, "location", run_dir, None, a.max_turns, a.wall_min).run()
        if not meta["submitted"]:
            sys.exit(f"location stage did not finish: {meta['status']}")
        draw_plans(project, run_dir / "location" / "final")
    elif a.stage == "location":
        rerun_location(project, a, run_dir, fb)
    todo = a.classes or classes_of(project)
    if a.stage == "all":
        stop_if_spent()
        run_classes(a, run_dir, todo)
    elif a.stage == "classes":
        stop_if_spent()
        failed = rerun_classes(a, run_dir, todo, fb)
        if failed:
            sys.exit(f"class agents did not finish: {failed}; their earlier results are kept")
        if a.reconcile_after:
            stop_if_spent()
            reconcile(project, a, run_dir)
            stop_if_spent()
            relocate(project, a, run_dir)
    if a.stage in ("all", "reconcile"):
        stop_if_spent()
        reconcile(project, a, run_dir)
    if a.stage in ("all", "relocate"):
        stop_if_spent()
        relocate(project, a, run_dir)
    if a.stage in ("all", "join"):
        join_stage(project, run_dir)


if __name__ == "__main__":
    main()
