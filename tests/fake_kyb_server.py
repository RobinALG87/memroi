"""Stand-in for ``kyb-server journal`` in the offline kyb_journal tests.

It takes the command line, hook payloads and MCP messages of the pinned
binary, keeps events in the current repository's ``.git`` directory and
misbehaves on request. ``test_kyb_journal_backend.py`` starts it through a
small launcher that passes the path of a ``behaviour.json`` file first.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

STORE = Path(".git/fake-journal.jsonl")
WAITS = Path(".git/fake-waits.jsonl")

SESSION = {"session": {"type": "string"}}
TOOLS: dict[str, dict[str, Any]] = {
    "journal_search": {
        "required": ["q"],
        "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
    },
    "journal_recent": {"properties": {"limit": {"type": "integer"}}},
    "journal_show": {
        "required": ["session"],
        "properties": {**SESSION, "start": {"type": "integer"}},
    },
    "journal_why": {
        "required": ["path", "line"],
        "properties": {"path": {"type": "string"}, "line": {"type": "integer"}},
    },
    "journal_digest": {"required": ["session"], "properties": SESSION},
}


def events() -> list[dict[str, Any]]:
    if not STORE.exists():
        return []
    return [json.loads(line) for line in STORE.read_text("utf-8").splitlines()]


def append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def hook(behaviour: dict[str, Any], agent: str, event: str, *options: str) -> int:
    payload = json.load(sys.stdin)
    if behaviour.get("one_at_a_time"):
        # All families share HOME, as they share KYB's embedding process.
        busy = Path(os.environ["HOME"]) / "busy"
        busy.mkdir()
        time.sleep(0.02)
        busy.rmdir()
    if event == behaviour.get("hook_hangs"):
        time.sleep(30)
    if event == behaviour.get("hook_fails"):
        print(f"cannot write {os.getcwd()}/.git", file=sys.stderr)
        return 1
    if event != behaviour.get("hook_loses"):
        row = {"agent": agent, "event": event, "options": options, "payload": payload}
        append(STORE, {**row, "env": dict(os.environ)})
    return 0


def wait(behaviour: dict[str, Any], *options: str) -> int:
    append(WAITS, {"options": options, "events": len(events())})
    if behaviour.get("wait_fails"):
        print("kyb journal: journal wait timed out", file=sys.stderr)
        return 2
    count = len(events())
    report = {
        "ready": True,
        "events": count,
        "eligible_chunks": count,
        "vectors": count,
        "skipped": 0,
        "pending": 0,
        **behaviour.get("wait_report", {}),
    }
    print(behaviour.get("wait_prints", json.dumps(report, indent=2)))
    return 0


def call(behaviour: dict[str, Any], name: str, arguments: dict[str, Any]) -> Any:
    if name == behaviour.get("tool_crashes"):
        # Crash once, so that the test can see the next probe start a new server.
        flag = Path(".git/fake-crashed")
        if not flag.exists():
            flag.touch()
            os._exit(3)
    if name == "journal_search":
        found = [e for e in events() if arguments["q"] in json.dumps(e["payload"])]
        return found[: arguments.get("limit", 5)]
    if name == "journal_recent":
        return sorted({e["payload"]["session_id"] for e in events()})
    raise KeyError(f"no such session for {name}")


def mcp(behaviour: dict[str, Any]) -> int:
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        method, params = message["method"], message.get("params") or {}
        if method == "initialize":
            version = behaviour.get("version", "0.10.9")
            info = {"name": "kyb-journal", "version": version}
            result: dict[str, Any] = {"serverInfo": info, "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": name,
                        "description": f"Fake {name}.",
                        "annotations": {
                            "readOnlyHint": name != behaviour.get("writes")
                        },
                        "inputSchema": {"type": "object", **schema},
                    }
                    for name, schema in TOOLS.items()
                    if name != behaviour.get("tool_missing")
                ]
            }
        else:
            try:
                data = json.dumps(
                    call(behaviour, params["name"], params.get("arguments") or {})
                )
                result = {"content": [{"type": "text", "text": data}]}
            except KeyError as exc:
                text = f"error: {exc.args[0]}"
                result = {"content": [{"type": "text", "text": text}], "isError": True}
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}))
        sys.stdout.flush()
    return 0


def main(behaviour_file: str, journal: str, command: str, *rest: str) -> int:
    assert journal == "journal", journal
    behaviour = json.loads(Path(behaviour_file).read_text("utf-8"))
    return {"hook": hook, "wait": wait, "mcp": mcp}[command](behaviour, *rest)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
