"""Prepare a fresh checkout for use (idempotent, no network, no API calls).

usage: python tools/bootstrap.py

1. Cache seeds: data/<project>/cache_seed/* -> runs/kit_cache/ (when missing). They are the derived facts of the
   model (element table, centres, nearest segments, room / wall / cell columns) that otherwise take many minutes and
   several GB of RAM to rebuild from the IFC files.
2. Example runs: examples/<name>/ (EXAMPLE.json names project and tag) is linked as runs/mep_harness/<project>/<tag>,
   so the scorer, the join and the app see it like a run of your own.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def seeds() -> list[str]:
    cache = ROOT / "runs" / "kit_cache"
    done = []
    for f in sorted(ROOT.glob("data/*/cache_seed/*")):
        dst = cache / f.name
        if not dst.exists():
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            done.append(f.name)
    return done


def examples() -> list[str]:
    done = []
    for m in sorted(ROOT.glob("examples/*/EXAMPLE.json")):
        e = json.loads(m.read_text())
        link = ROOT / "runs" / "mep_harness" / e["project"] / e["tag"]
        if link.exists() or link.is_symlink():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(os.path.relpath(m.parent, link.parent), target_is_directory=True)
        except OSError:  # no symlinks (e.g. Windows without developer mode): copy
            shutil.copytree(m.parent, link)
        done.append(f"{e['project']}/{e['tag']}")
    return done


def main() -> None:
    print("cache seeds copied:", seeds() or "none needed")
    print("example runs linked:", examples() or "none needed")


if __name__ == "__main__":
    main()
