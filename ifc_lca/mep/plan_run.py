"""Plan stage runner (2026-10-23): one agent per building writes the PlanRecipe of its architectural IFC model(s)
(BRIEF_plan.md, ifc_lca/mep/plan.py). The parent builds the plan facts (cached by the files' sha1); the agent works in
the MEP kernel's sandbox (stage `plan`) and finishes with submit(check_id, review, facts_note, report sections).

usage: python -m ifc_lca.mep.plan_run NAME IFC [IFC ...] [--tag T] [--max-turns N] [--wall-min M]

The model comes from EI_PROVIDER (ifc_lca/config/providers.yaml; default azure_ds_v41_flash_thinking). Writes
runs/mep_plan/<NAME>/<tag>/plan/{checks, final (recipe.json, cells.parquet, cells.csv, plans/), REPORT.md,
facts_note.md, review.json, run_meta.json, transcript.jsonl}.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ifc_lca.mep import plan
from ifc_lca.mep.run import SECTION_TITLES, SECTIONS, MepAgent, tools, unpack_inline_fields
from ifc_lca.scout import scout as sc

OUT = sc.REPO / "runs" / "mep_plan"
EARLY = 0.3  # a submit before this share of the turn budget is asked once whether it is finished


class PlanAgent(MepAgent):
    def __init__(self, name: str, paths: list[Path], tag: str, max_turns: int = 300, wall_min: float = 100):
        self.project = None
        self.stage, self.building, self.ifc_class = "plan", name, "plan"
        self.paths = [Path(p) for p in paths]
        self.facts = plan.build(self.paths, sc.CACHE)
        self.run_dir = OUT / name / tag
        self.dir = self.run_dir / "plan"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_turns, self.wall_s, self.max_cost = max_turns, wall_min * 60, None
        self.messages, self.masked, self.calls, self.notes = [], set(), [], []
        self.cells, self.status, self.submitted = 0, "running", None
        self.streak, self.last_shape = 0, None
        self.forced_choice_ok, self.finishing = True, False
        self.confirmed: set[int] = set()
        self.peer_note = ""
        self.tools = tools("plan")

    def kernel_spec(self) -> tuple[list[str], list[Path]]:
        return ["plan", str(self.facts), str(self.dir)], []

    def first_message(self) -> str:
        o = plan.Facts(self.facts)
        t = o.elements
        cls = t.groupby("class").agg(elements=("model", "size"), with_mesh=("has_mesh", "sum"),
                                     parts_of_another=("part_of", lambda s: int(s.notna().sum())))
        cls = cls.sort_values("elements", ascending=False).head(30)
        st = o.storeys.sort_values(["model", "placement_z_m"])
        sp = o.spaces
        spn = (sp.groupby(["model", "storey"]).size().to_string() if sp is not None and len(sp) else "none")
        return (f"Building **{self.building}**: {len(self.paths)} IFC model(s): "
                f"{', '.join(p.name for p in self.paths)}. The plan facts `o` are loaded: {len(t):,} elements, "
                f"{int(t.has_mesh.sum()):,} with a mesh, {o.meta['spaces']} spaces.\n\nClasses (elements, with a mesh, "
                f"parts of another element):\n{cls.to_string()}\n\nStoreys:\n{st.to_string(index=False)}\n\n"
                f"Spaces per storey:\n{spn}\n\nBudget: {self.max_turns} turns and {self.wall_s / 60:.0f} minutes; "
                f"the harness tells you when half and 80 % are used. Begin.")

    def _places_nothing(self, res: dict) -> bool:
        return res.get("areas", 0) == 0

    def check_submit(self, args: dict, forced: bool) -> str | None:
        keys = set(self.tools[1]["function"]["parameters"]["properties"])
        args = unpack_inline_fields(args, keys)
        res, err = self._check(args.get("check_id"))
        if err:
            return err
        if not res.get("ok"):
            return f"check {res['check_id']} has problems: {res.get('problems', [])[:3]}. Fix them."
        if not forced:
            used = len(self.calls)
            if used < EARLY * self.max_turns and "early" not in self.notes:
                self.notes.append("early")
                return (f"you have used {used} of {self.max_turns} turns ({(time.time() - self.t0) / 60:.0f} of "
                        f"{self.wall_s / 60:.0f} minutes). If the areas still miss what the file can close, keep "
                        f"working; if this is your finished judgement, call submit again.")
            if self._places_nothing(res) and res["check_id"] not in self.confirmed:
                self.confirmed.add(res["check_id"])
                return (f"check {res['check_id']} gives no area. If the file truly encloses nothing, call submit "
                        f"again with the same check and say why in your report.")
            missing = [s for s in SECTIONS + ("facts_note",) if not str(args.get(s, "")).strip()]
            if missing:
                return f"empty report sections: {missing}."
            review = args.get("review") if isinstance(args.get("review"), list) else []
            bad = [i for i, it in enumerate(review) if not isinstance(it, dict) or it.get("kind") not in sc.REVIEW_KINDS
                   or not isinstance(it.get("members"), int) or not str(it.get("what", "")).strip()]
            if bad:
                return f"review items {bad[:5]}: each needs where, members (integer), kind {list(sc.REVIEW_KINDS)}, what."
        self.write_final(res, args)
        return None

    def write_final(self, res: dict, args: dict) -> None:
        src = self.dir / "checks" / f"check_{res['check_id']:02d}"
        final = self.dir / "final"
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(src, final)
        try:
            plan.draw(plan.Facts(self.facts), final)
        except Exception as exc:  # noqa: BLE001 - pictures are for people
            self.notes.append(f"plans not drawn: {type(exc).__name__}: {exc}"[:300])
        review = [it for it in (args.get("review") or []) if isinstance(it, dict)]
        note = str(args.get("facts_note", "")).strip() or "(empty)"
        (final / "facts_note.md").write_text(note + "\n", encoding="utf-8")
        lines_ = [f"### {self.building} / plan", "", f"Final check {res['check_id']}: {res.get('areas')} areas, "
                  f"{res.get('area_m2')} m2.", "", "```",
                  json.dumps(res.get("levels"), ensure_ascii=False, indent=1, default=str)[:8000], "```", ""]
        for i, s in enumerate(SECTIONS, 1):
            lines_ += [f"{i}. **{SECTION_TITLES[s]}**", "", str(args.get(s, "")).strip() or "(empty)", ""]
        lines_ += ["**How far the areas hold (for the location and class agents)**", "", note, "",
                   "7. **Effort** (harness)", "", self.effort_text(), "", "8. **Review items**", ""]
        if review:
            lines_ += ["| where | members | kind | what |", "|---|---|---|---|"]
            lines_ += [f"| {it.get('where')} | {it.get('members')} | {it.get('kind')} | "
                       f"{str(it.get('what', '')).replace('|', '/').replace(chr(10), ' ')} |" for it in review]
        else:
            lines_.append("(none)")
        (self.dir / "REPORT.md").write_text("\n".join(lines_) + "\n", encoding="utf-8")
        (self.dir / "review.json").write_text(json.dumps({"review": review}, ensure_ascii=False, indent=1))
        self.submitted = {"check_id": res["check_id"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("ifc", nargs="+", type=Path)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--max-turns", type=int, default=300)  # 2026-10-23: 150 cut some runs short
    ap.add_argument("--wall-min", type=float, default=100)
    a = ap.parse_args(argv)
    t0 = time.time()
    meta = PlanAgent(a.name, a.ifc, a.tag, a.max_turns, a.wall_min).run()
    print(json.dumps({k: meta.get(k) for k in ("status", "turns", "checks", "cost_usd")}), round(time.time() - t0))


if __name__ == "__main__":
    main()
