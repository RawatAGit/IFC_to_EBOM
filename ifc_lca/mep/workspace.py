"""What a chat session works on, as objects for its Python session (kernel.py, stage "session").

A session has its own folder: pack/<name>/ and run/ are copies, so nothing it does reaches the project pack or a finished
run until a person keeps the change. `run` reads and writes the copy; `ui` is how the session shows things on the page.
Both parts talk through <session>/events.jsonl, one JSON object per line (emit).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from ifc_lca.mep import lines
from ifc_lca.mep.project import load

EVENTS = "events.jsonl"
MAX_TABLE_ROWS = 5000
STAGES = ("all", "classes")


def emit(root: Path, **event) -> None:
    event["ts"] = dt.datetime.now().isoformat(timespec="seconds")
    with (root / EVENTS).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def read_events(root: Path) -> list[dict]:
    p = root / EVENTS
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def _csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, keep_default_na=False) if p.exists() else pd.DataFrame()


class RunWorkspace:
    """The session's copy of a run, read fresh on every access."""

    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def classes(self) -> list[str]:
        return sorted(p.name for p in (self.root / "classes").glob("*") if p.is_dir())

    @property
    def lines(self) -> pd.DataFrame:
        """The E-BOM: block, designation, unit, measured, elements, classes, sources, billed."""
        return _csv(self.root / "join" / "building_lines.csv")

    @property
    def elements(self) -> pd.DataFrame:
        """Every billed element with the block it ended on (final_block) and how (block_via)."""
        return _csv(self.root / "join" / "element_blocks.csv")

    @property
    def derived(self) -> pd.DataFrame:
        """Lines made by a stated rule rather than a modelled element."""
        parts = [_csv(f).assign(ifc_class=f.parents[1].name) for f in sorted(self.root.glob("classes/*/final/derived.csv"))]
        parts = [p for p in parts if len(p)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    @property
    def review(self) -> pd.DataFrame:
        """What the agents could not settle."""
        p = self.root / "join" / "review.json"
        return pd.DataFrame(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else pd.DataFrame()

    @property
    def location(self) -> pd.DataFrame:
        """token -> block, rule, flag of the location step."""
        p = self.root / "location" / "final" / "location.csv"
        return pd.read_csv(p, index_col="token", keep_default_na=False) if p.exists() else pd.DataFrame()

    def class_table(self, ifc_class: str) -> pd.DataFrame:
        """Every element of a class: token, outcome, designation, unit, qty, block, rule, block_reason ..."""
        return _csv(self.root / "classes" / ifc_class / "final" / "elements.csv")

    def save_class(self, ifc_class: str, table: pd.DataFrame) -> None:
        """Save an edited class table; ui.rejoin() checks it and then rebuilds the E-BOM."""
        table.to_csv(self.root / "classes" / ifc_class / "final" / "elements.csv", index=False)

    def report(self, ifc_class: str = "location") -> str:
        """The written report of the location step or of a class agent."""
        d = self.root / "location" if ifc_class == "location" else self.root / "classes" / ifc_class
        return (d / "REPORT.md").read_text(encoding="utf-8") if (d / "REPORT.md").exists() else ""


class UIHooks:
    """What the session can do on the page."""

    def __init__(self, root: Path, name: str, o, run: RunWorkspace):
        self.root, self.name, self.o, self.run = Path(root), name, o, run
        self.dir = self.root / "ui"
        self.dir.mkdir(exist_ok=True)
        self.shown = len(list(self.dir.glob("table_*.csv")))
        self.rebase()
        self.keep_measured()

    def _state(self) -> dict[str, str]:
        out = {}
        for c in self.run.classes:
            h = hashlib.sha1()
            for f in ("elements.csv", "derived.csv"):
                p = self.run.root / "classes" / c / "final" / f
                h.update(p.read_bytes() if p.exists() else b"")
            out[c] = h.hexdigest()
        return out

    def rebase(self) -> None:
        """The class tables as they stand are the checked ones."""
        self.base = self._state()

    def keep_measured(self) -> None:
        """The quantities as the agents measured them, for rejoin to compare with: the first copy of each class remains."""
        d = self.root / "measured"
        d.mkdir(exist_ok=True)
        for c in self.run.classes:
            f = self.run.root / "classes" / c / "final" / "elements.csv"
            if f.exists() and not (d / f"{c}.csv").exists():
                shutil.copy2(f, d / f"{c}.csv")

    def changed_quantities(self, ifc_class: str) -> pd.DataFrame:
        """Billed elements whose quantity differs from what was measured (token, measured, now)."""
        was, now = _csv(self.root / "measured" / f"{ifc_class}.csv"), self.run.class_table(ifc_class)
        if was.empty or now.empty:
            return pd.DataFrame(columns=["token", "measured", "now"])
        q = lambda t: pd.to_numeric(t.set_index("token")["qty"], errors="coerce")  # noqa: E731
        t = pd.DataFrame({"measured": q(was), "now": q(now)}).dropna(subset=["measured"])
        billed = now.set_index("token")["outcome"].reindex(t.index) == "bill"
        return t[billed & ((t["measured"] - t["now"]).abs() > 1e-6)].rename_axis("token").reset_index()

    @property
    def selection(self) -> dict:
        """What the person has selected on the page: block, designation, unit, billed, tokens (may be empty)."""
        p = self.dir / "selection.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def show_table(self, df: pd.DataFrame, title: str = "") -> None:
        """Show a table in the chat (the first 5,000 rows)."""
        self.shown += 1
        f = self.dir / f"table_{self.shown}.csv"
        pd.DataFrame(df).head(MAX_TABLE_ROWS).to_csv(f, index=False)
        emit(self.root, type="table", title=title, file=f.name, rows=len(df))

    def show_diff(self, before: pd.DataFrame, after: pd.DataFrame, title: str = "What changes") -> pd.DataFrame:
        """Show the lines that differ between two E-BOM tables (columns block, designation, unit and billed or qty)."""
        val = lambda t: "billed" if "billed" in t.columns else "qty"  # noqa: E731
        key = [c for c in ("block", "designation", "unit") if c in before.columns and c in after.columns]
        a = before.groupby(key, as_index=False)[val(before)].sum().rename(columns={val(before): "before"})
        b = after.groupby(key, as_index=False)[val(after)].sum().rename(columns={val(after): "after"})
        t = a.merge(b, on=key, how="outer").fillna({"before": 0.0, "after": 0.0})
        t["change"] = (t["after"] - t["before"]).round(3)
        t = t[t["change"].abs() > 1e-6]
        t = t.reindex(t["change"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        self.show_table(t, title)
        return t

    def highlight(self, tokens: list, label: str = "") -> None:
        """Mark elements (o.table index / token) on the map."""
        tokens = [str(t) for t in tokens]
        (self.dir / "highlight.json").write_text(json.dumps({"tokens": tokens, "label": label}, ensure_ascii=False))
        emit(self.root, type="highlight", label=label, n=len(tokens))

    def rejoin(self, off_catalogue: dict | None = None, hand_quantities: str = "") -> dict:
        """Check every class table changed since the last rejoin, then rebuild the E-BOM and the workbook of this session
        (Python only, no model calls). Nothing is written while a table has problems. off_catalogue: {designation:
        {'family': id, 'evidence': text}} answers billed names the catalogue does not list. A billed element's quantity is
        what was measured: hand_quantities holds the person's own words when they gave a different figure, and the page
        shows it."""
        from ifc_lca.mep.facts import covers, element_table

        project = load(self.name, self.root / "pack")  # read again: the session may have changed the pack
        project.apply_runtime_overrides(self.run.root)
        now, versions = self._state(), lines.location_versions(self.run.root)
        changed = [c for c in self.run.classes if now[c] != self.base.get(c)]
        problems, checked, total_hand = {}, {}, 0
        for c in changed:
            final = self.run.root / "classes" / c / "final"
            seen = lines.seen_location(self.run.root, final.parent, versions)  # a class answers to the step it worked from
            loc = pd.read_csv(seen, index_col="token", keep_default_na=False)
            given = json.loads((final / "check.json").read_text()).get("off_catalogue", {}) if (final / "check.json").exists() else {}
            members = list(self.o.table.index[self.o.table["ifc_class"] == c])
            derived = _csv(final / "derived.csv")
            tmp = Path(tempfile.mkdtemp(prefix="check_", dir=self.root))
            res = lines.check(project, loc, members, _csv(final / "elements.csv"), derived if len(derived) else None, tmp,
                              None, 1.0, {**given, **(off_catalogue or {})}, c)
            hand = self.changed_quantities(c)
            if len(hand) and not hand_quantities:
                res["ok"] = False
                res["problems"] = res["problems"] + [
                    f"{len(hand)} billed elements differ from the measured quantity, e.g. "
                    f"{hand.head(3).to_dict('records')}. Quantities come from the model: a rounding or an allowance is never "
                    f"spread over elements. Put the table back, or pass hand_quantities with the person's own words if they "
                    f"gave this figure."]
            if res["ok"]:
                checked[c] = tmp
                total_hand += len(hand)
            else:
                problems[c] = res["problems"]
                shutil.rmtree(tmp, ignore_errors=True)
        if problems:
            print("Not rejoined: the E-BOM is unchanged until these are fixed.", json.dumps(problems, ensure_ascii=False)[:3000])
            for t in checked.values():
                shutil.rmtree(t, ignore_errors=True)
            return {"ok": False, "problems": problems}
        for c, tmp in checked.items():
            final = self.run.root / "classes" / c / "final"
            for f in tmp.iterdir():
                shutil.copy2(f, final / f.name)
            shutil.rmtree(tmp, ignore_errors=True)
        dirs = [self.run.root / "classes" / c for c in self.run.classes]
        res = lines.join(project, self.run.root / "location", dirs, self.run.root / "join",
                         element_table(project.model), covers(project.model))
        self.rebase()
        out = {"ok": True, "changed_classes": changed, **{k: res[k] for k in ("lines", "metres_billed", "pieces", "review_items")}}
        emit(self.root, type="rejoined", **out)
        if total_hand:
            emit(self.root, type="hand_quantities", n=total_hand, text=hand_quantities)
        print(out)
        return out

    def spawn_run(self, stage: str = "classes", classes: list[str] | None = None, note: str = "") -> str:
        """Ask the person to start agents: stage 'classes' reruns the named classes, 'all' runs the whole chain. It costs
        money, so it only asks: nothing starts until the person clicks. Say so in your reply and end your turn."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        if stage == "classes" and not classes:
            raise ValueError("name the classes to rerun")
        emit(self.root, type="spawn_request", stage=stage, classes=classes or [], note=note)
        return "asked the person; nothing has started"
