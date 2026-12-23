"""Persistent Python session of one CodeAct scout (runs inside the bubblewrap sandbox).

usage: python -m ifc_lca.scout.kernel BUILDING IfcClass WORKDIR

Protocol: JSON lines. The parent writes requests to stdin; the kernel answers on a duplicate of
the original stdout (fd 1 itself is pointed at /dev/null so stray C-level writes cannot corrupt
the channel).

    parent -> kernel   {"op": "exec", "code": str, "cell": int}
    kernel -> parent   {"op": "result", "cell": int, "output": str, "error": bool, "elapsed_s": float}
    kernel -> parent   {"op": "read", "kwargs": {...}}            (try_rule's text reader)
    parent -> kernel   {"op": "read_result", "batch": {...}} | {"op": "read_result", "error": str}
    kernel -> parent   {"op": "ready", "load_s": float, "n_members": int} | {"op": "fatal", "error": str}

The reader model runs in the parent: the sandbox has no network and no API keys.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

CLIP_HEAD, CLIP_TAIL = 9500, 3000
TRY_PRINT = 12000  # below the cell clip, so the summary is never cut in the middle

_proto_out = _proto_in = None  # set by main(): the protocol channel, separate from fd 0/1


def open_channel() -> None:
    global _proto_out, _proto_in
    _proto_out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    _proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 0)
    os.dup2(devnull, 1)


def send(msg: dict) -> None:
    _proto_out.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")
    _proto_out.flush()


def clip(text: str, cell: int) -> str:
    if len(text) <= CLIP_HEAD + CLIP_TAIL:
        return text
    cut = len(text) - CLIP_HEAD - CLIP_TAIL
    return f"{text[:CLIP_HEAD]}\n...[{cut:,} characters clipped; the full text is in _out[{cell}]: slice or search it, printing it whole is clipped again]...\n{text[-CLIP_TAIL:]}"


def proxy_reader(**kwargs):
    """try_rule's reader, executed by the parent."""
    from ifc_lca.engine.contracts_core import ReadBatch

    payload = {"guide": kwargs["guide"], "note": kwargs.get("note"), "items": kwargs["items"],
               "fields": [f.model_dump() for f in kwargs["fields"]],
               "examples": [e.model_dump() for e in kwargs["examples"]]}
    send({"op": "read", "kwargs": payload})
    reply = json.loads(_proto_in.readline())
    if reply.get("error"):
        raise RuntimeError(f"reader failed: {reply['error']}")
    return ReadBatch.model_validate(reply["batch"])


class Run(dict):
    """A try_rule result; prints as one line so a bare call does not repeat the summary."""

    def __repr__(self) -> str:
        return (f"<try_rule run {self['run_id']}: full={self['full']}, "
                f"report_errors={len(self.get('report_errors', []))}>")


def make_try_rule(k, workdir: Path):
    from ifc_lca.scout.try_rule import _short, evaluate

    runs = workdir / "runs"
    store_path = workdir / "readings.json"
    store = json.loads(store_path.read_text()) if store_path.exists() else {}
    counter = [len(list(runs.glob("try_*")))] if runs.exists() else [0]

    def try_rule(report, full: bool = False) -> Run:
        """Run a draft NodeReport (dict or list of rules) through the engine; see the brief."""
        counter[0] += 1
        run_id = counter[0]
        out_dir = runs / f"try_{run_id:02d}"
        raw = report.model_dump() if hasattr(report, "model_dump") else report
        out = evaluate(k, json.loads(json.dumps(raw, default=str)), reader_fn=proxy_reader, store=store,
                       full=full, out_dir=out_dir)
        store_path.write_text(json.dumps(store, ensure_ascii=False, default=str))
        out = {"run_id": run_id, "full": full, **out}
        if "schema_error" in out:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "try_rule_result.json").write_text(json.dumps(out, indent=1))
        else:
            res = json.loads((out_dir / "try_rule_result.json").read_text())
            (out_dir / "try_rule_result.json").write_text(
                json.dumps({"run_id": run_id, "full": full, **res}, ensure_ascii=False, indent=1))
        text = json.dumps(_short(out), ensure_ascii=False, indent=1, default=str)
        if len(text) > TRY_PRINT:
            text = text[:TRY_PRINT] + f"\n...[clipped; the returned dict and runs/try_{run_id:02d}/ hold all of it]"
        print(text)
        return Run(json.loads(json.dumps(out, default=str)))

    return try_rule


def run_cell(code: str, ns: dict, cell: int) -> tuple[str, bool]:
    import linecache

    name = f"<cell {cell}>"
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)  # tracebacks show the cell's lines
    buf = io.StringIO()
    error = False
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code, filename=name, mode="exec")
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body = tree.body[:-1]
            exec(compile(tree, name, "exec"), ns)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), name, "eval"), ns)
                if value is not None:
                    print(repr(value))
        except BaseException as exc:  # noqa: BLE001 - every failure is reported to the scout
            if isinstance(exc, (SystemExit, KeyboardInterrupt)):
                print(f"{type(exc).__name__} ignored: the session keeps running")
            elif isinstance(exc, SyntaxError):
                error = True
                print("".join(traceback.format_exception_only(exc)).rstrip())
            else:
                error = True
                tb = traceback.extract_tb(exc.__traceback__)
                frames = [f for f in tb if f.filename.startswith("<cell")
                          or ("ifc_lca" in f.filename and not f.filename.endswith("scout/kernel.py"))][-6:]
                print("Traceback (most recent call last):")
                print("".join(traceback.format_list(frames)).rstrip())
                print(f"{type(exc).__name__}: {exc}")
    return buf.getvalue(), error


def main() -> None:
    building, ifc_class, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    open_channel()
    t0 = time.time()
    try:
        import numpy as np
        import pandas as pd

        from ifc_lca.scout.views import wrap
        from ifc_lca.scout.kit import load

        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 30)
        pd.set_option("display.max_colwidth", 60)
        pd.set_option("display.max_rows", 60)
        k = wrap(load(building, ifc_class))
        k.add_census_feature()  # geom:census_volume_m3 where an optional census file measured a volume (P9)
        _ = k.df  # build the member tables once, up front
    except BaseException as exc:  # noqa: BLE001
        send({"op": "fatal", "error": f"{type(exc).__name__}: {exc}"[:2000]})
        return
    outs: dict[int, str] = {}
    ns = {"__name__": "__scout__", "k": k, "pd": pd, "np": np, "json": json, "math": math, "Counter": Counter,
          "try_rule": make_try_rule(k, workdir), "_out": outs}
    send({"op": "ready", "load_s": round(time.time() - t0, 1), "n_members": len(k.members)})
    for line in _proto_in:
        req = json.loads(line)
        if req.get("op") != "exec":
            continue
        t = time.time()
        output, error = run_cell(req["code"], ns, req["cell"])
        outs[req["cell"]] = output
        send({"op": "result", "cell": req["cell"], "output": clip(output, req["cell"]) or "(no output)", "error": error,
              "elapsed_s": round(time.time() - t, 1)})


if __name__ == "__main__":
    main()
