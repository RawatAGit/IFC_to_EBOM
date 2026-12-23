"""Python in a venv (as on a server): the IFC reader and the agent sandboxes use the venv's packages."""
import os
import sys
from pathlib import Path

from ifc_lca.ingest import convert
from ifc_lca.scout import scout


def test_schema_python_symlink_is_not_resolved(tmp_path, monkeypatch):
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    os.symlink(sys.executable, venv_python)  # a venv's python is a link to the base interpreter
    seen = {}
    monkeypatch.setattr(convert, "convert_ifc", lambda ifc, db, py: seen.setdefault("py", py) and {})
    convert.main(["--ifc", "m.ifc", "--output-db", str(tmp_path / "o.duckdb"), "--schema-python", str(venv_python)])
    assert seen["py"] == venv_python.absolute()
    assert seen["py"] != Path(sys.executable).resolve()


def test_sandbox_keeps_the_running_python_visible(tmp_path):
    args = scout.sandbox_args(tmp_path)
    binds = [i for i, a in enumerate(args) if a == "--ro-bind" and args[i + 1] == sys.prefix]
    assert binds, "the interpreter's prefix is not bound"
    last_hide = max(i for i, a in enumerate(args) if a == "--tmpfs")
    assert binds[-1] > last_hide  # bound after every hide, so no hidden folder covers it
