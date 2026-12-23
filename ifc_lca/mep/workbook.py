"""The blocks of an estimator's E-BOM workbook: the tab names and block titles only, for a project's block template.

Expected layout: one sheet per floor tab; each block is a pair of columns (designation, quantity) under a header cell
that names the designation column (HEADERS), with the block title above that header. Blocks can stand side by side and
below each other. In a plumbing workbook (discipline LVV) the two rows above the header are read as
"<location> / <system>". A section stacked under another one in the same column is a row with no quantity and no digit
next to an empty row; its id is "<block title> / <section title>".

Block id = "<discipline> | <tab> | <title>".
"""

from __future__ import annotations

import re
from pathlib import Path

import openpyxl

# the first word(s) of the designation column's header; a company name may follow it. The join writes the first one.
HEADERS = ("suunittelunimike", "designation", "item name", "product name")


def _s(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip() if v not in (None, "") else ""


def is_header(text: str) -> bool:
    return text.casefold().startswith(HEADERS)


def _next_section(g, cell, r: int, c: int) -> int | None:
    """After a gap of blank rows in column c: the title row of a stacked section of the same block (a row with no
    quantity, then lines with quantities before the next header of the column), or None when the column ends, the
    next block's titles follow, or loose lines with no title follow (side notes)."""
    def has_qty(rr):
        return (g[rr][c + 1] if c + 1 < len(g[rr]) else None) not in (None, "")

    rows = [rr for rr in range(r, len(g)) if cell(rr, c)]
    if not rows or has_qty(rows[0]):
        return None
    for rr in rows:
        if is_header(cell(rr, c)):
            return None
        if has_qty(rr):
            return rows[0]
    return None


def _sheet_titles(g: list[list], discipline: str):
    """The block titles of one sheet, column by column."""
    cell = lambda r, c: _s(g[r][c]) if 0 <= r < len(g) and 0 <= c < len(g[r]) else ""  # noqa: E731
    top: dict[int, int] = {}
    for c, h in sorted((c, r) for r, row in enumerate(g) for c, v in enumerate(row) if is_header(_s(v))):
        titles = []
        for r in range(top.get(c, 0), h):
            t = cell(r, c) or cell(r, c - 1)
            if t and not t.startswith("(") and not is_header(t):
                titles.append(t)
        titles = titles[-2:] if discipline == "LVV" else titles[-1:]
        base = " / ".join(dict.fromkeys(titles)) or "?"
        yield base
        blank, r = 0, h + 1
        while r < len(g):
            name = cell(r, c)
            if not name:
                blank += 1
                if blank >= 2:
                    nxt = _next_section(g, cell, r, c)
                    if nxt is None:
                        break
                    yield f"{base} / {cell(nxt, c)}"  # a section stacked below a gap
                    blank, r = 0, nxt + 1
                    continue
                r += 1
                continue
            if is_header(name):
                break
            q = g[r][c + 1] if c + 1 < len(g[r]) else None
            if q in (None, "") and not re.search(r"\d", name) and (blank == 1 or not cell(r + 1, c)):
                yield f"{base} / {name}"
            blank = 0
            r += 1
        top[c] = r


def template(books: dict[str, Path]) -> dict:
    """{discipline: {tab: [block id, ...]}} of {discipline: workbook}, in workbook order."""
    out: dict = {}
    for disc, path in books.items():
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        for ws in wb.worksheets:
            for title in _sheet_titles([list(r) for r in ws.iter_rows(values_only=True)], disc):
                ids = out.setdefault(disc, {}).setdefault(ws.title, [])
                bid = f"{disc} | {ws.title} | {title}"
                while bid in ids:
                    bid += " (2)"
                ids.append(bid)
        wb.close()
    return out
