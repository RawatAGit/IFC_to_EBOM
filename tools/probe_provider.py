"""One tiny request through the harness's own chat path (ifc_lca/scout/scout.py Chat) to check a provider row and its
key: the same client, headers, tool format and price meter as an agent turn. Costs well under one cent.

usage: EI_PROVIDER=<row> <ROW_KEY_VARIABLE>=... python tools/probe_provider.py
Prints the reply, the tokens and the cost of the call as JSON; exit code 1 when the call fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOOL = [{"type": "function", "function": {
    "name": "answer", "description": "Give your answer.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}]


def main() -> int:
    from ifc_lca.scout.scout import Chat

    try:
        chat = Chat()
        resp, usage = chat([{"role": "user", "content": "Reply with the word ready via the answer tool."}], TOOL,
                           "auto")
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}))
        return 1
    msg = resp.choices[0].message
    calls = [c.function.arguments for c in (msg.tool_calls or [])]
    print(json.dumps({"ok": True, "row": chat.row.name, "model": chat.row.model, "reply": (msg.content or "")[:200],
                      "tool_calls": calls, **usage}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
