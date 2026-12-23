"""A project pack of the MEP takeoff harness: ifc_lca/mep/projects/<name>/project.yaml and the files it names.

Everything project-specific (the model, the template, the estimator's rules, conventions, vocabulary, documents,
the stick rounding) comes from the pack; the harness code holds none of it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd
import yaml

PACKS = Path(__file__).resolve().parent / "projects"
ITEM = re.compile(r"(?:- |\* |\d+[.)]\s+)")  # a top-level list item of a rules or conventions file
GENERATED_TEMPLATE, COMPILED_RULES = "generated_template.json", "compiled_rules.json"  # a run's own (runtime_setup.py)


def norm(name: str) -> str:
    """Designation key for lookups: case, hyphens, spaces, × / * folded."""
    return re.sub(r"[\s\-]+", " ", str(name).upper().replace("×", "X").replace("*", "")).strip()


@dataclass
class Project:
    name: str
    dir: Path
    cfg: dict = field(repr=False)

    @property
    def model(self) -> str:
        return self.cfg["model"]

    @cached_property
    def template(self) -> dict:
        return json.loads((self.dir / self.cfg["template"]).read_text())

    @cached_property
    def blocks(self) -> list[str]:
        return [b for tabs in self.template.values() for ids in tabs.values() for b in ids]

    @property
    def tabs(self) -> list[str]:
        return [f"{d} | {t}" for d, tabs in self.template.items() for t in tabs]

    @property
    def not_filled(self) -> set[str]:
        return set(self.cfg.get("not_filled") or [])

    @cached_property
    def fillable(self) -> set[str]:
        return {b for b in self.blocks if tab_of(b) not in self.not_filled}

    def path(self, key: str) -> Path:
        return self.dir / self.cfg["inputs"][key]

    @cached_property
    def vocabulary(self) -> dict:
        return yaml.safe_load(self.path("vocabulary").read_text())

    @cached_property
    def unit_of(self) -> dict[str, str]:
        """normalised designation -> the unit of its vocabulary family (m or kpl)."""
        out = {}
        for f in self.vocabulary.get("families", []):
            for n in f.get("names_covered") or f.get("names") or []:
                if f.get("unit"):
                    out[norm(n)] = f["unit"]
        return out

    @cached_property
    def kind_of(self) -> dict[str, str]:
        """normalised designation -> vocabulary family kind."""
        out = {}
        for f in self.vocabulary.get("families", []):
            for n in f.get("names_covered") or f.get("names") or []:
                out[norm(n)] = f.get("kind")
        return out

    @cached_property
    def billing_classes(self) -> dict[str, tuple[str, ...]]:
        """normalised designation -> the IFC classes its vocabulary family's ifc_evidence names (the classes that
        bill it); designations of a family that names no class are absent."""
        out, key = {}, self.cfg.get("catalogue_codes")
        for f in self.vocabulary.get("families", []):
            cls = tuple(dict.fromkeys(re.findall(r"Ifc[A-Za-z]+", str((f.get("ifc_evidence") or {}).get("ifc_class")))))
            for n in list(f.get("names_covered") or f.get("names") or []) + list((f.get(key) if key else None) or {}):
                if cls:
                    out[norm(n)] = cls
        return out

    @cached_property
    def catalogue(self) -> pd.DataFrame:
        """The contractor's catalogue as the pack lists it: one row per designation (the vocabulary families'
        names_covered and the names of their product codes, the family key project.yaml ``catalogue_codes`` names),
        with family, kind, unit, discipline, pattern, code and confidence. A billed line names one of these; anything
        else is answered at the check and goes to review."""
        rows, key = [], self.cfg.get("catalogue_codes")
        for f in self.vocabulary.get("families", []):
            codes = (f.get(key) if key else None) or {}
            for n in dict.fromkeys(list(f.get("names_covered") or f.get("names") or []) + list(codes)):
                rows.append({"name": n, "family": f.get("id"), "kind": f.get("kind"), "unit": f.get("unit"),
                             "discipline": f.get("discipline"), "pattern": f.get("pattern"),
                             "code": codes.get(n), "confidence": f.get("confidence")})
        t = pd.DataFrame(rows, columns=["name", "family", "kind", "unit", "discipline", "pattern", "code",
                                        "confidence"])
        t["key"] = t["name"].map(norm)
        return t.drop_duplicates(["key", "family"]).reset_index(drop=True)

    @property
    def rounding(self) -> dict:
        return self.cfg.get("rounding") or {}

    def statements(self) -> list[tuple[str, str]]:
        """The statements of the pack's text inputs (rules, conventions; markdown or text files, not the block
        instructions) as (id, text): the statements an agent traces to its rules at submit. id = '<input key>:<n>'. A
        file with list items ("- ", "* ", "1. " at the line start) gives its top-level items with their indented
        continuation lines; a file of plain prose gives its paragraphs (headings left out)."""
        out = []
        for key, rel in self.cfg["inputs"].items():
            p = self.dir / rel
            if key == "block_instructions" or p.suffix not in (".md", ".txt") or p.is_dir():
                continue
            out += [(f"{key}:{i}", t) for i, t in enumerate(statement_texts(p.read_text(encoding="utf-8")), 1)]
        return out

    def apply_compiled_rules(self, compiled: dict) -> None:
        """Overlay the parameters compiled from the stated rules (runtime_setup.compile_rules) on this project in
        memory; project.yaml is not changed. A connectors rule of the pack itself wins; output options the rules state
        win over the pack's."""
        if compiled.get("rounding_rules"):
            self.cfg["rounding_rules"] = compiled["rounding_rules"]
        for key, keep in (("not_filled", set(self.tabs)), ("catalogue_snap", None)):
            have = list(self.cfg.get(key) or [])
            have += [x for x in compiled.get(key) or [] if x not in have and (keep is None or x in keep)]
            if have:
                self.cfg[key] = have
        if isinstance(compiled.get("connectors"), dict) and not self.cfg.get("connectors"):
            self.cfg["connectors"] = compiled["connectors"]
        stated = {k: v for k, v in (compiled.get("output_options") or {}).items() if v is not None}
        if stated:  # what the rules state about empty blocks and tabs (lines.output_options)
            self.cfg["output_options"] = {**(self.cfg.get("output_options") or {}), **stated}
        self.__dict__.pop("fillable", None)

    def apply_runtime_overrides(self, base_dir: Path) -> None:
        """A run's own template and compiled rules (``base_dir``: the run folder, or an agent's folder holding copies
        of them), when the run made them (runtime_setup.py)."""
        t, c = Path(base_dir) / GENERATED_TEMPLATE, Path(base_dir) / COMPILED_RULES
        if t.exists():
            self.__dict__["template"] = json.loads(t.read_text(encoding="utf-8"))
            for k in ("blocks", "fillable"):
                self.__dict__.pop(k, None)
            self._template_path = t
        if c.exists():
            self.apply_compiled_rules(json.loads(c.read_text(encoding="utf-8")))

    @cached_property
    def text_lines(self) -> list[tuple[str, int, str]]:
        """Every non-empty line of the pack's text inputs (markdown files and the text files of input folders) as
        (file name, line number, text), inputs in precedence order."""
        keys = self.precedence + [k for k in self.cfg["inputs"] if k not in self.precedence]
        out = []
        for key in keys:
            p = self.dir / self.cfg["inputs"][key]
            for f in sorted(p.iterdir()) if p.is_dir() else [p]:
                if f.suffix not in (".md", ".txt"):
                    continue
                out += [(f.name, i, t.strip()) for i, t in enumerate(f.read_text(encoding="utf-8").splitlines(), 1)
                        if t.strip()]
        return out

    @property
    def precedence(self) -> list[str]:
        """Input keys in the order that wins when two inputs disagree (project.yaml ``precedence``)."""
        return [k for k in self.cfg.get("precedence") or [] if k in self.cfg["inputs"]]

    def inputs_text(self) -> str:
        """The pack's files as a list for the agent (paths it can open in its session), and which input wins when
        two disagree."""
        template = getattr(self, "_template_path", self.dir / self.cfg["template"])
        lines = [f"- `{template}`: the template, {{discipline: {{tab: [block id, ...]}}}}"]
        for key, rel in self.cfg["inputs"].items():
            p = self.dir / rel
            what = ", ".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else f"{p.stat().st_size // 1000} kB"
            lines.append(f"- `{p}` ({key}): {what}")
        if len(self.precedence) > 1:
            lines.append(f"\nWhere two inputs disagree, the one earlier in this order wins: "
                         f"{' > '.join(self.precedence)}. Name each disagreement you find in a review item.")
        return "\n".join(lines)


def statement_texts(text: str) -> list[str]:
    """The statements of one rules text: its top-level list items with their indented continuation lines, or, in a
    text with no list items, its paragraphs (headings left out)."""
    lines = text.splitlines()
    if any(ITEM.match(ln) for ln in lines):
        items: list[str] = []
        for line in lines:
            m = ITEM.match(line)
            if m:
                items.append(line[m.end():].strip())
            elif items and line.startswith("  ") and line.strip():
                items[-1] += " " + line.strip()
        return items
    paras, cur = [], []
    for line in lines + [""]:
        s = line.strip()
        if s and not s.startswith("#"):
            cur.append(s)
        elif cur:
            paras.append(" ".join(cur))
            cur = []
    return paras


def tab_of(block: str) -> str:
    return " | ".join(block.split(" | ")[:2])


def load(name: str, root: Path = PACKS) -> Project:
    d = root / name
    return Project(name, d, yaml.safe_load((d / "project.yaml").read_text()))
