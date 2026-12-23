"""Helpers to make a project pack for a new model (used by the app; also usable from the command line).

    python tools/pack_tools.py new PACK [--from my_project]          copy pack_template/ (or an existing pack) to a new pack
    python tools/pack_tools.py vocabulary PACK CATALOGUE.csv|xlsx  build vocabulary.yaml from a catalogue table
    python tools/pack_tools.py template PACK TEMPLATE.json|csv|xlsx  set the block template
    python tools/pack_tools.py documents PACK FILE [FILE ...]   add documents (PDF / DOC(X) / XLSX / TXT / MD -> text)

A pack lives in ifc_lca/mep/projects/<PACK>/ and its model data in data/<PACK>/ (model/ for the IFC files, expert/
for an expert E-BOM to score against, <file>.four_tables.duckdb for the converted model). Nothing here calls a model.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "ifc_lca" / "mep" / "projects"
TEMPLATE = ROOT / "pack_template"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
CATALOGUE_COLS = ("name", "unit", "kind", "discipline")  # required; optional: family, code, ifc_class, pattern, meaning
UNITS = {"m": ("m", "metre", "meter", "metres", "meters", "jm"),     # the two units the check bills (check.UNITS),
         "kpl": ("kpl", "pcs", "pc", "piece", "pieces", "ea", "each", "st")}   # and how a vocabulary may write them
ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
EXCEL = (".xlsx", ".xlsm", ".xls")
BLOCK_INSTRUCTIONS = "BLOCK_INSTRUCTIONS.md"
CONVENTIONS_MARK = "<!-- conventions: {file} (keep this line: the text below it is saved as the conventions) -->"
MARK_RE = re.compile(r"(?m)^<!-- conventions: .*-->[ \t]*\n?")


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise ValueError("pack name: lower-case letters, digits and _ only, starting with a letter (2-41 characters)")
    return name


def packs() -> list[str]:
    return sorted(p.name for p in PACKS.iterdir() if (p / "project.yaml").exists()) if PACKS.exists() else []


def slug(title: str) -> str:
    """A pack name from a free project title: lower case, äåöü folded, other characters to _, a letter first."""
    s = re.sub(r"[^a-z0-9]+", "_", title.lower().translate(str.maketrans("äåöü", "aaou"))).strip("_") or "project"
    if s[0].isdigit():
        s = "p_" + s
    s = s[:40].rstrip("_")
    return s if len(s) >= 2 else s + "_p"


def unique_pack_name(title: str) -> str:
    """slug(title), with _2, _3 ... appended while a pack or data folder of that name exists."""
    base = slug(title)[:36].rstrip("_")
    base = base if len(base) >= 2 else base + "_p"
    name, i = base, 2
    while (PACKS / name).exists() or (ROOT / "data" / name).exists():
        name, i = f"{base}_{i}", i + 1
    return check_name(name)


def set_key(text: str, key: str, value: str | None) -> str:
    """A project.yaml text with the top-level scalar ``key`` set to ``value`` (None: removed); comments are kept."""
    pat = re.compile(rf"(?m)^{re.escape(key)}:.*(?:\n|$)")
    if value is None:
        return pat.sub("", text)
    line = f"{key}: {value}\n"
    return pat.sub(lambda m: line, text, count=1) if pat.search(text) else text.rstrip() + "\n" + line


def new_pack(name: str, source: str | None = None, title: str | None = None) -> Path:
    """A new pack from pack_template/ (or a copy of an existing pack, with its model key set to the new name); with a
    ``title``, project.yaml's name and title are the title."""
    check_name(name)
    dst = PACKS / name
    if dst.exists():
        raise FileExistsError(f"pack {name} exists")
    src = PACKS / source if source else TEMPLATE
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "plan_recipe"))
    y = dst / "project.yaml"
    text = y.read_text(encoding="utf-8").replace("PACK_NAME", name)
    cfg = yaml.safe_load(text)
    if source:  # a copied pack keeps its rules and vocabulary, but not the other model's paths
        text = re.sub(r"(?m)^model:\s*\S+", f"model: {name}", text)
        text = re.sub(r"(?m)^(rooms_model|plan_recipe):.*$", r"# \g<0>", text)
    if title is not None:
        quoted = json.dumps(title, ensure_ascii=False)
        text = set_key(set_key(text, "name", quoted), "title", quoted)
    y.write_text(text, encoding="utf-8")
    (ROOT / "data" / name / "model").mkdir(parents=True, exist_ok=True)
    assert cfg is not None
    return dst


def decode(data: bytes) -> str:
    """Text of an uploaded file: the first of ENCODINGS that decodes it (latin-1 always does)."""
    for enc in ENCODINGS:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _delimiter(text: str, suffix: str) -> str | None:
    """The column separator under which the first 30 non-empty lines most consistently give >= 2 columns."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:30]
    best, score = None, (0.0, 0)
    for d in ("\t", ";", ",") if suffix == ".tsv" else (",", ";", "\t"):
        counts = Counter(len(r) for r in csv.reader(lines, delimiter=d))
        n, k = counts.most_common(1)[0] if counts else (0, 0)
        if n >= 2 and (k / len(lines), n) > score:
            best, score = d, (k / len(lines), n)
    if best is None and lines:
        try:
            best = csv.Sniffer().sniff("\n".join(lines), delimiters="\t;,").delimiter
        except csv.Error:
            pass
    return best


def read_table(path: Path) -> pd.DataFrame:
    """A catalogue or block table: Excel (first sheet), or CSV / TSV / TXT in any common encoding with , ; or tab."""
    if path.suffix.lower() in EXCEL:
        return pd.read_excel(path, dtype=str).fillna("")
    text = decode(path.read_bytes())
    head = next((ln for ln in text.splitlines() if ln.strip()), "")
    delim = _delimiter(text, path.suffix.lower()) or ","
    try:
        rows = [(i, len(r), len("\0".join(r).rstrip("\0").split("\0")))  # fields, without trailing empty ones
                for i, r in enumerate(csv.reader(io.StringIO(text), delimiter=delim), 1) if any(r)]
        long = [(i, n) for i, _, n in rows[1:] if n > rows[0][1]]
        if long:  # more fields than the header: no column can be trusted
            raise ValueError(f"line {long[0][0]} has {long[0][1]} fields, the header {rows[0][1]}")
        t = pd.read_csv(io.StringIO(text), dtype=str, sep=delim, index_col=False).fillna("")
        if t.shape[1] < 2 and any(c in head for c in ",;\t"):
            raise ValueError("only one column was found")
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"Could not parse table {path.name}: {exc}. Check column separators (, ; or tab) or upload "
                         f".xlsx.") from None
    return t


def vocabulary_from_catalogue(t: pd.DataFrame, title: str = "Contractor designations") -> dict:
    """One family per (family or kind, discipline, unit, ifc_class); names_covered = the catalogue names; codes =
    name -> code where given."""
    t = t.rename(columns={c: c.strip().lower() for c in t.columns})
    miss = [c for c in CATALOGUE_COLS if c not in t.columns]
    if miss:
        raise ValueError(f"catalogue needs the columns {', '.join(CATALOGUE_COLS)}; missing: {', '.join(miss)}")
    for c in ("family", "code", "ifc_class", "pattern", "meaning"):
        if c not in t.columns:
            t[c] = ""
    t = t[t["name"].str.strip() != ""].copy()
    unit_of = {a: u for u, names in UNITS.items() for a in names}
    units = t["unit"].str.strip().str.lower().str.rstrip(".")
    bad = sorted(set(t.loc[~units.isin(unit_of), "unit"]))
    if bad:  # a unit the check refuses would send every line of that name to review
        raise ValueError(f"unit must be m (metres) or kpl (pieces; pcs, pc and ea are read as kpl); found {bad}")
    t["unit"] = units.map(unit_of)
    t["family"] = [f or f"{k}_{d}_{u}".lower() for f, k, d, u in zip(t.family, t.kind, t.discipline, t.unit)]
    fams = []
    for (fam, disc, unit, cls), g in t.groupby(["family", "discipline", "unit", "ifc_class"], sort=False):
        f = {"id": re.sub(r"\W+", "_", str(fam)).strip("_").lower() or "family", "discipline": disc,
             "kind": g.kind.iloc[0], "unit": unit}
        if g.pattern.str.strip().any():
            f["pattern"] = g.pattern[g.pattern.str.strip() != ""].iloc[0]
        if g.meaning.str.strip().any():
            f["meaning_en"] = g.meaning[g.meaning.str.strip() != ""].iloc[0]
        if cls:
            f["ifc_evidence"] = {"ifc_class": cls}
        f["names_covered"] = list(dict.fromkeys(g.name.str.strip()))
        f["codes"] = {n.strip(): c.strip() for n, c in zip(g.name, g.code) if c.strip()}
        fams.append(f)
    return {"vocabulary": title, "families": fams, "naming_rules": [], "not_items": [], "open_questions": []}


def set_vocabulary(pack: str, path: Path) -> int:
    d = PACKS / pack
    if path.suffix.lower() in (".yaml", ".yml"):
        v = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(v, dict) or "families" not in v:
            raise ValueError("a vocabulary yaml needs a top-level `families:` list")
    else:
        v = vocabulary_from_catalogue(read_table(path))
        cfg_path = d / "project.yaml"
        text = cfg_path.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^catalogue_codes:\s*\S+", "catalogue_codes: codes", text)
        cfg_path.write_text(text, encoding="utf-8")
    (d / "vocabulary.yaml").write_text(yaml.safe_dump(v, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return sum(len(f.get("names_covered") or []) for f in v["families"])


def template_from_table(t: pd.DataFrame) -> dict:
    t = t.rename(columns={c: c.strip().lower() for c in t.columns})
    if not {"discipline", "tab", "block"} <= set(t.columns):
        raise ValueError("a template table needs the columns discipline, tab, block")
    out: dict = {}
    for disc, tab, blk in zip(t.discipline, t.tab, t.block):
        if str(blk).strip():
            ids = out.setdefault(disc.strip(), {}).setdefault(tab.strip(), [])
            ids.append(f"{disc.strip()} | {tab.strip()} | {blk.strip()}")
    return out


def template_from_workbooks(books: dict[str, Path]) -> dict:
    """{discipline: workbook} in the estimator's E-BOM workbook layout (a header cell above each block's lines, the
    block title above it, one sheet per tab): the tab and block titles only (ifc_lca/mep/workbook.py)."""
    sys.path.insert(0, str(ROOT))
    from ifc_lca.mep import workbook

    return workbook.template({d: Path(p) for d, p in books.items()})


def set_template(pack: str, path: Path, discipline: str | None = None) -> int:
    """The block template from a JSON file, an E-BOM workbook of one discipline, or a table (discipline, tab, block);
    the pack then has a fixed template (any template_mode and block instructions are cleared)."""
    d = PACKS / pack
    suf = path.suffix.lower()
    if suf == ".json":
        t = json.loads(path.read_text(encoding="utf-8"))
    elif suf in EXCEL and discipline:
        if suf == ".xls":
            raise ValueError("an E-BOM workbook must be .xlsx or .xlsm (save the .xls file as .xlsx)")
        t = template_from_workbooks({discipline: path})
        old = json.loads((d / "template.json").read_text()) if (d / "template.json").exists() else {}
        t = {**{k: v for k, v in old.items() if k != discipline and not _is_placeholder(old)}, **t}
    else:
        t = template_from_table(read_table(path))
    if not t or not all(isinstance(v, dict) for v in t.values()):
        raise ValueError("template: {discipline: {tab: [block id, ...]}} expected")
    (d / "template.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    _fixed_template(d)
    return sum(len(b) for tabs in t.values() for b in tabs.values())


def _fixed_template(d: Path) -> None:
    y = d / "project.yaml"
    text = y.read_text(encoding="utf-8")
    new = re.sub(r"(?m)^\s+block_instructions:.*(?:\n|$)", "", set_key(text, "template_mode", None))
    if new != text:
        y.write_text(new, encoding="utf-8")
        (d / BLOCK_INSTRUCTIONS).unlink(missing_ok=True)


def set_block_instructions(pack: str, text: str | None = None, path: Path | None = None,
                           mode: str = "from_instructions") -> str:
    """No block template: the run builds one (ifc_lca/mep/runtime_setup.py). With mode whole_building, one block for
    the whole building per discipline (any instructions are removed). Otherwise, with instructions (``text`` and / or
    the text of the file at ``path``) they go to BLOCK_INSTRUCTIONS.md and the run's model reads them (template_mode
    from_instructions); without, the run makes one block per discipline and storey (template_mode auto)."""
    d = PACKS / pack
    fixed = mode in ("auto", "whole_building")
    body = "" if fixed else "\n\n".join(t.strip() for t in (text or "", document_text(path) if path else "")
                                        if t.strip())
    y = d / "project.yaml"
    cfg = re.sub(r"(?m)^\s+block_instructions:.*(?:\n|$)", "", y.read_text(encoding="utf-8"))
    if body:
        (d / BLOCK_INSTRUCTIONS).write_text(body + "\n", encoding="utf-8")
        cfg = re.sub(r"(?m)^inputs:.*$", lambda m: f"{m.group(0)}\n  block_instructions: {BLOCK_INSTRUCTIONS}", cfg,
                     count=1)
        mode = "from_instructions"
    else:
        (d / BLOCK_INSTRUCTIONS).unlink(missing_ok=True)
        mode = "whole_building" if mode == "whole_building" else "auto"
    cfg = set_key(cfg, "template_mode", mode)
    if mode == "from_instructions" and (yaml.safe_load(cfg).get("inputs") or {}).get("block_instructions") is None:
        raise ValueError("project.yaml has no block-style inputs: mapping")
    y.write_text(cfg, encoding="utf-8")
    return mode


def _text_inputs(pack_dir: Path) -> tuple[Path, Path | None]:
    """The pack's rules file (PROJECT_RULES.md when project.yaml names none) and its conventions file, if any."""
    cfg = yaml.safe_load((pack_dir / "project.yaml").read_text(encoding="utf-8")) or {}
    inp = cfg.get("inputs") or {}
    conv = pack_dir / inp["conventions"] if inp.get("conventions") else None
    return pack_dir / inp.get("rules", "PROJECT_RULES.md"), conv


def read_merged_rules(pack_dir: Path) -> str:
    """Rules and conventions as one text (one box on a page): the rules file, then a marker line, then the
    conventions file. write_merged_rules splits them back, so statement ids (rules:n, conventions:n) stay apart. An
    empty conventions file adds no marker line."""
    rules, conv = _text_inputs(pack_dir)
    text = rules.read_text(encoding="utf-8") if rules.exists() else ""
    conv_text = conv.read_text(encoding="utf-8") if conv is not None and conv.exists() else ""
    if conv_text.strip():
        mark = CONVENTIONS_MARK.format(file=conv.name)
        text = text.rstrip() + f"\n\n{mark}\n\n" + conv_text
    return text


def write_merged_rules(pack_dir: Path, text: str) -> None:
    """Save a read_merged_rules text: above the marker line to the rules file, below it to the conventions file. A
    text with no marker line is all rules; the conventions file remains as it is."""
    rules, conv = _text_inputs(pack_dir)
    m = MARK_RE.search(text)
    if m and conv is not None:
        rules.write_text(text[:m.start()].rstrip() + "\n", encoding="utf-8")
        conv.write_text(text[m.end():].lstrip("\n"), encoding="utf-8")
    else:
        rules.write_text(MARK_RE.sub("", text), encoding="utf-8")
    y = pack_dir / "project.yaml"
    cfg = yaml.safe_load(y.read_text(encoding="utf-8")) or {}
    if "rules" not in (cfg.get("inputs") or {}):  # a pack whose rules were not an input yet
        y.write_text(re.sub(r"(?m)^inputs:.*$", lambda m: f"{m.group(0)}\n  rules: {rules.name}",
                            y.read_text(encoding="utf-8"), count=1), encoding="utf-8")


def append_rules(text: str, extra: str) -> str:
    """A read_merged_rules ``text`` with the rules ``extra`` added after its rules: above the conventions marker line
    when it has one, so they are saved as rules, not conventions."""
    text, extra = text.strip(), extra.strip()
    if not extra:
        return text + "\n" if text else ""
    m = MARK_RE.search(text)
    if not m:
        return (text + "\n\n" if text else "") + extra + "\n"
    head = text[:m.start()].rstrip()
    return (head + "\n\n" if head else "") + extra + "\n\n" + text[m.start():] + "\n"


def replace_rule(text: str, old: str, new: str) -> str:
    """A read_merged_rules ``text`` with the rule ``old`` (word for word) replaced in place by ``new``, so the rules
    never state both; when ``old`` is empty or not found, ``new`` is added (append_rules)."""
    old, new = old.strip(), new.strip()
    if old and old in text:
        return text.replace(old, new, 1).strip() + "\n"
    return append_rules(text, new)


def set_rules(pack: str, text: str | None = None, path: Path | None = None, merge_conventions: bool = True) -> Path:
    """The pack's rules from ``text`` and / or the text of the file at ``path`` (joined). With ``merge_conventions``
    the text may carry the conventions below read_merged_rules' marker line, saved back to their own file; text with
    no marker replaces the rules file only. Returns the rules file."""
    d = PACKS / pack
    body = append_rules(text or "", document_text(path) if path else "")
    if merge_conventions:
        write_merged_rules(d, body)
    else:
        _text_inputs(d)[0].write_text(body, encoding="utf-8")
    return _text_inputs(d)[0]


def _is_placeholder(t: dict) -> bool:
    return t == json.loads((TEMPLATE / "template.json").read_text())


def document_text(path: Path) -> str:
    """Plain text of an uploaded document: PDF, DOCX (paragraphs and table rows), legacy DOC (antiword, catdoc or
    LibreOffice), Excel (every sheet), or a text file in any common encoding."""
    suf = path.suffix.lower()
    if suf == ".pdf":
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    if suf == ".docx":
        import docx

        d = docx.Document(str(path))
        rows = [" | ".join(c.text.strip() for c in row.cells) for t in d.tables for row in t.rows]
        return "\n".join([p.text for p in d.paragraphs] + [r for r in rows if r.strip(" |")])
    if suf == ".doc":
        return _legacy_doc(path)
    if suf in EXCEL:
        out = []
        for sheet, t in pd.read_excel(path, sheet_name=None, header=None, dtype=str).items():
            rows = [" | ".join(str(v).strip() for v in r if pd.notna(v) and str(v).strip())
                    for r in t.itertuples(index=False)]
            out.append(f"[Sheet: {sheet}]\n" + "\n".join(r for r in rows if r))
        return "\n\n".join(out)
    return decode(path.read_bytes())


def _legacy_doc(path: Path) -> str:
    """A Word 97-2003 file through the first converter that reads it: antiword, catdoc, LibreOffice."""
    for cmd in (["antiword", "-w", "0", "-m", "UTF-8.txt", str(path)], ["catdoc", "-d", "utf-8", str(path)]):
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return decode(r.stdout)
    with tempfile.TemporaryDirectory() as tmp:  # LibreOffice to .docx: its table rows keep their cells apart
        try:
            r = subprocess.run(["soffice", "--headless", "--convert-to", "docx", "--outdir", tmp, str(path)],
                               capture_output=True, timeout=180)
            out = Path(tmp) / (path.stem + ".docx")
            if r.returncode == 0 and out.exists():
                return document_text(out)
        except (OSError, subprocess.TimeoutExpired):
            pass
    raise ValueError(f"Could not read legacy .doc file {path.name}; please save as .docx, .txt, or .pdf.")


def add_documents(pack: str, paths: list[Path]) -> list[str]:
    d = PACKS / pack / "documents"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for p in paths:
        name = p.stem + (".md" if p.suffix.lower() == ".md" else ".txt")
        if name in out:  # spec.doc and spec.txt in one upload: the second keeps its type in the name, not overwrite
            name = f"{p.stem}_{p.suffix.lstrip('.').lower()}.txt"
        (d / name).write_text(document_text(p), encoding="utf-8")
        out.append(name)
    return out


def create_pack_atomic(title: str, source: str | None = None, *, vocabulary: Path | None = None,
                       template: Path | None = None, template_discipline: str | None = None,
                       template_text: str | None = None, template_file: Path | None = None,
                       template_mode: str | None = None, rules_text: str | None = None, rules_file: Path | None = None,
                       documents: list[Path] = (), dynamic_rules: bool = True) -> tuple[str, list[str]]:
    """A whole pack from a free title and uploads in one step: on any error nothing is kept (pack and data folder
    removed) and the error names the upload it concerns. Without a template the run builds one (set_block_instructions).
    A blank project (no ``source``) starts with no conventions, and with no rules unless some are given: the
    template's sample text is not kept. Returns (pack name, what was set)."""
    if not title.strip():
        raise ValueError("Enter a project name.")
    name = unique_pack_name(title)
    new_pack(name, source, title=title.strip())
    if source is None:
        (PACKS / name / "CONVENTIONS.md").write_text("", encoding="utf-8")
        if rules_text is None and rules_file is None:
            (PACKS / name / "PROJECT_RULES.md").write_text("", encoding="utf-8")
    done: list[str] = []

    def step(label: str, fn, *args):
        try:
            return fn(*args)
        except Exception as exc:
            raise ValueError(f"{label}: {exc}") from exc

    try:
        y = PACKS / name / "project.yaml"
        if dynamic_rules:
            y.write_text(set_key(y.read_text(encoding="utf-8"), "dynamic_rules", "true"), encoding="utf-8")
        if vocabulary:
            n = step(f"Company vocabulary ({vocabulary.name})", set_vocabulary, name, vocabulary)
            done.append(f"vocabulary: {n} names")
        if template:
            n = step(f"Block template ({template.name})", set_template, name, template, template_discipline)
            done.append(f"template: {n} blocks")
        elif template_mode == "whole_building":
            done.append("template: " + set_block_instructions(name, mode="whole_building"))
        elif template_mode != "auto" and (template_mode == "from_instructions" or (template_text or "").strip()
                                          or template_file):
            done.append("template: " + step("Block instructions", set_block_instructions, name, template_text,
                                            template_file))
        else:
            done.append("template: " + set_block_instructions(name, mode="auto"))
        if rules_text is not None or rules_file:
            done.append(f"rules: {step('Rules', set_rules, name, rules_text, rules_file).name}")
        if documents:
            done.append("documents: " + ", ".join(step("Project documents", add_documents, name,
                                                       [Path(p) for p in documents])))
    except Exception:
        shutil.rmtree(PACKS / name, ignore_errors=True)
        shutil.rmtree(ROOT / "data" / name, ignore_errors=True)
        raise
    return name, done


def starter_catalogue_csv() -> bytes:
    """The generic starter catalogue of pack_template/vocabulary.yaml (the one a new project starts with) as a table to
    download and fill: one row per name, the columns set_vocabulary reads (family, ifc_class, pattern and meaning
    keep the families as they are when the table is uploaded again)."""
    v = yaml.safe_load((TEMPLATE / "vocabulary.yaml").read_text(encoding="utf-8"))
    rows = [{"name": n, "unit": f["unit"], "kind": f["kind"], "discipline": f["discipline"], "family": f["id"],
             "ifc_class": (f.get("ifc_evidence") or {}).get("ifc_class", ""), "pattern": f.get("pattern", ""),
             "meaning": f.get("meaning_en", "")} for f in v["families"] for n in f["names_covered"]]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def add_vocabulary_family(pack_dir: Path, names: list[str], unit: str, kind: str, discipline: str,
                          ifc_class: str = "", pattern: str = "", meaning: str = "") -> tuple[str, int]:
    """A person defines catalogue names the run lacked (the review's "no catalogue" items): the names go into the
    pack's vocabulary.yaml as one family (id from kind, discipline and unit), added to that family when it exists with
    the same unit. Returns (family id, names added)."""
    unit_of = {a: u for u, alts in UNITS.items() for a in alts}
    u = unit_of.get(str(unit).strip().lower().rstrip("."))
    if u is None:
        raise ValueError("unit must be m (metres) or kpl (pieces)")
    names = list(dict.fromkeys(n.strip() for n in names if n and n.strip()))
    if not names or not kind.strip() or not discipline.strip():
        raise ValueError("give at least one name, a kind and a discipline")
    path = Path(pack_dir) / "vocabulary.yaml"
    v = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None) or {}
    fams = v.setdefault("families", [])
    fid = re.sub(r"\W+", "_", f"{kind}_{discipline}_{u}").strip("_").lower()
    fam = next((f for f in fams if f.get("id") == fid), None)
    if fam is not None and fam.get("unit") != u:
        raise ValueError(f"family {fid} exists in {fam.get('unit')}")
    if fam is None:
        fam = {"id": fid, "discipline": discipline.strip(), "kind": kind.strip(), "unit": u}
        if pattern.strip():
            fam["pattern"] = pattern.strip()
        if meaning.strip():
            fam["meaning_en"] = meaning.strip()
        if ifc_class.strip():
            fam["ifc_evidence"] = {"ifc_class": ifc_class.strip()}
        fam.update(names_covered=[], codes={})
        fams.append(fam)
    have = list(fam.get("names_covered") or [])
    new = [n for n in names if n not in have]
    fam["names_covered"] = have + new
    path.write_text(yaml.safe_dump(v, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return fid, len(new)


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    cmd, *rest = argv
    if cmd == "new":
        src = rest[rest.index("--from") + 1] if "--from" in rest else None
        print(new_pack(rest[0], src))
    elif cmd == "vocabulary":
        print(set_vocabulary(rest[0], Path(rest[1])), "names")
    elif cmd == "template":
        print(set_template(rest[0], Path(rest[1]), rest[2] if len(rest) > 2 else None), "blocks")
    elif cmd == "documents":
        print(add_documents(rest[0], [Path(p) for p in rest[1:]]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
