"""A minimal in-process stand-in for the Honcho v3 HTTP API (tests only).

It answers the routes the pinned Codex plugin and ``HonchoServer`` call,
records every request and stores the messages the plugin sends, so the
real plugin entrypoint can be exercised without Docker. It is not a
Honcho implementation: the peer context it returns is canned.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tests.honcho_fakes import FakeServer

_NOW = "2026-01-01T00:00:00Z"


class FakeHonchoApi:
    def __init__(self, *, representation: str = "", peer_card: list[str] | None = None):
        self.requests: list[tuple[str, str, Any]] = []
        self.messages: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.representation = representation
        self.peer_card = list(peer_card or [])
        self.queue: dict[str, dict[str, int]] = {}
        self.conclusions: dict[tuple[str, str], int] = {}
        self.dreams: list[dict[str, Any]] = []
        self.search_results: list[dict[str, Any]] = [
            {
                "id": "m1",
                "content": "Uses pnpm in all repos",
                "peer_id": "user",
                "created_at": _NOW,
            }
        ]
        # Whole-workspace search sees every peer's messages, not only the
        # user's: the codex row proves the workspace scope in HTTP tests.
        self.workspace_search_results: list[dict[str, Any]] = [
            {**self.search_results[0], "session_id": "s1"},
            {
                "id": "m2",
                "content": "Assistant codex also uses pnpm",
                "peer_id": "codex",
                "session_id": "s1",
                "created_at": _NOW,
            },
        ]
        self.chat_reply: str = "User uses pnpm in all repositories."
        self.fail_messages = False
        self._lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # quiet
                return

            def _reply(self, status: int, payload: Any) -> None:
                raw = b"" if payload is None else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = None
                status, payload = api.route(self.command, self.path, body)
                self._reply(status, payload)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _handle

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "FakeHonchoApi":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # -- routing ---------------------------------------------------------------

    def route(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        with self._lock:
            self.requests.append((method, path, body))
        bare = path.split("?", 1)[0]
        if bare == "/health":
            return 200, {"status": "ok"}
        if bare == "/openapi.json":
            return 200, {"info": {"version": "3.8.0"}}
        if method == "POST" and bare == "/v3/workspaces":
            return 200, self._obj(body.get("id"))
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/(peers|sessions)", bare)
        if m and method == "POST":
            return 200, self._obj(body.get("id"), workspace_id=m.group(1))
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/sessions/([^/]+)/peers", bare)
        if m:
            return 200, self._obj(m.group(2), workspace_id=m.group(1))
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/sessions/([^/]+)/messages", bare)
        if m and method == "POST":
            if self.fail_messages:
                return 503, {"detail": "unavailable"}
            out = []
            with self._lock:
                bucket = self.messages.setdefault((m.group(1), m.group(2)), [])
                for item in (body or {}).get("messages") or []:
                    row = dict(item)
                    bucket.append(row)
                    out.append(
                        {
                            "id": f"m{len(bucket)}",
                            "content": row.get("content", ""),
                            "peer_id": row.get("peer_id", ""),
                            "session_id": m.group(2),
                            "workspace_id": m.group(1),
                            "metadata": row.get("metadata") or {},
                            "created_at": row.get("created_at") or _NOW,
                            "token_count": 1,
                        }
                    )
            return 200, out
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/search", bare)
        if m and method == "POST":
            limit = int((body or {}).get("limit") or 10)
            rows = self._filter_rows(
                self.workspace_search_results, (body or {}).get("filters") or {}
            )
            return 200, list(rows[:limit])
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/sessions/([^/]+)/search", bare)
        if m and method == "POST":
            limit = int((body or {}).get("limit") or 10)
            rows = [
                row
                for row in self.workspace_search_results
                if not row.get("session_id") or row.get("session_id") == m.group(2)
            ]
            return 200, list(rows[:limit])
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/peers/([^/]+)/context", bare)
        if m:
            params = urllib.parse.parse_qs(urllib.parse.urlparse(path).query)
            target = (params.get("target") or [None])[0]
            return 200, {
                "peer_id": m.group(2),
                "target_id": target or m.group(2),
                "representation": self.representation,
                "peer_card": self.peer_card,
            }
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/peers/([^/]+)/search", bare)
        if m and method == "POST":
            limit = int((body or {}).get("limit") or 10)
            rows = [
                row
                for row in self.search_results
                if not row.get("peer_id") or row.get("peer_id") == m.group(2)
            ]
            return 200, list(rows[:limit])
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/peers/([^/]+)/representation", bare)
        if m and method == "POST":
            return 200, {"representation": self.representation}
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/peers/([^/]+)/chat", bare)
        if m and method == "POST":
            return 200, {"content": self.chat_reply}
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/queue/status", bare)
        if m:
            q = self.queue.get(m.group(1)) or {"pending": 0, "in_progress": 0}
            return 200, {
                "total_work_units": 0,
                "completed_work_units": 0,
                "in_progress_work_units": q["in_progress"],
                "pending_work_units": q["pending"],
                "sessions": {},
            }
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/conclusions/list", bare)
        if m:
            filters = (body or {}).get("filters") or {}
            if "observer_id" in filters:
                key = (m.group(1), str(filters.get("observer_id")))
                total = self.conclusions.get(key, 0)
            else:
                # Workspace-wide (the family check): every observer's total.
                total = sum(
                    count for (ws, _observer), count in self.conclusions.items()
                    if ws == m.group(1)
                )
            return 200, {"items": [], "total": total, "page": 1, "size": 1, "pages": 1}
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/schedule_dream", bare)
        if m:
            self.dreams.append({"workspace": m.group(1), **(body or {})})
            return 204, None
        return 404, {"detail": "not found"}

    @staticmethod
    def _filter_rows(
        rows: list[dict[str, Any]], filters: dict[str, Any]
    ) -> list[dict[str, Any]]:
        out = list(rows)
        for key in ("peer_id", "session_id"):
            wanted = filters.get(key)
            if wanted is not None:
                out = [row for row in out if not row.get(key) or row.get(key) == wanted]
        return out

    @staticmethod
    def _obj(ident: Any, **extra: Any) -> dict[str, Any]:
        return {
            "id": str(ident),
            "metadata": {},
            "configuration": {},
            "created_at": datetime.now(timezone.utc).isoformat(),
            "is_active": True,
            **extra,
        }


class ObservedFakeServer(FakeServer):
    """``FakeServer`` plus the server observations the family check reads.

    Defaults describe a healthy run: no provider 4xx rows, no failed queue
    items, every queued entry stored (``messages_by_workspace`` gives each
    workspace's stored count), one explicit conclusion, and no embedding work
    due in the family's workspace. Tests change the attributes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.llm_rejections: list[tuple[float, int, bool]] = []
        self.embedding_rejections = 0
        self.failed_items = 0
        self.dreams_manual = 0
        self.dreams_auto = 0
        self.dreams_failed = 0
        self.dreams_interrupted = 0
        self.dreams_unfinished = 0
        self.embeddings_pending_due = 0
        self.embedding_sync_failed = 0
        # Successive answers of the embedding count; the default once empty.
        self.embeddings_due_script: list[int] = []
        # The next this many workspace count reads raise, as a failed psql does.
        self.count_read_failures = 0
        self.messages_by_workspace: dict[str, Callable[[], int]] = {}
        self.explicit_total: int | None = 1

    def llm_rejections_between(
        self, start: float, end: float
    ) -> list[tuple[float, int, bool]]:
        return [
            (at, status, upstream)
            for at, status, upstream in self.llm_rejections
            if start <= at <= end
        ]

    def llm_rejections_total(self) -> int:
        return len(self.llm_rejections)

    def embedding_rejections_total(self) -> int:
        return self.embedding_rejections

    def workspace_db_counts(self, workspace: str) -> dict[str, int]:
        if self.count_read_failures > 0:
            self.count_read_failures -= 1
            raise RuntimeError("workspace count query failed")
        stored = self.messages_by_workspace.get(workspace)
        if self.embeddings_due_script:
            due = self.embeddings_due_script.pop(0)
        else:
            due = self.embeddings_pending_due
        return {
            "failed_items": self.failed_items,
            "messages": int(stored()) if stored is not None else 0,
            "dreams_manual": self.dreams_manual,
            "dreams_auto": self.dreams_auto,
            "dreams_failed": self.dreams_failed,
            "dreams_interrupted": self.dreams_interrupted,
            "dreams_unfinished": self.dreams_unfinished,
            "embeddings_pending_due": due,
            "embedding_sync_failed": self.embedding_sync_failed,
        }

    def explicit_conclusion_total(self, workspace: str) -> int | None:
        return self.explicit_total

    def peer_search(
        self, workspace: str, peer: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        if getattr(self, "fail_tool", False):
            raise RuntimeError("honcho search HTTP 503")
        if hasattr(self, "tool_calls"):
            self.tool_calls.append(("search", workspace, peer, query, limit))
        proxy = getattr(self, "proxy", None)
        if proxy is not None and hasattr(proxy, "bump"):
            proxy.bump(calls=1, cost=0.0)
        return [
            {
                "content": f"matched {query}",
                "peer_id": peer,
                "created_at": _NOW,
            }
        ][:limit]

    def workspace_search(
        self, workspace: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        if getattr(self, "fail_tool", False):
            raise RuntimeError("honcho search HTTP 503")
        if hasattr(self, "tool_calls"):
            self.tool_calls.append(("workspace_search", workspace, query, limit))
        proxy = getattr(self, "proxy", None)
        if proxy is not None and hasattr(proxy, "bump"):
            proxy.bump(calls=1, cost=0.0)
        return [
            {
                "content": f"matched {query}",
                "peer_id": "user",
                "session_id": "s1",
                "created_at": _NOW,
            },
            {
                "content": f"matched {query}",
                "peer_id": "codex",
                "session_id": "s1",
                "created_at": _NOW,
            },
        ][:limit]

    def session_search(
        self, workspace: str, session_id: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        if getattr(self, "fail_tool", False):
            raise RuntimeError("honcho search HTTP 503")
        if hasattr(self, "tool_calls"):
            self.tool_calls.append(
                ("session_search", workspace, session_id, query, limit)
            )
        proxy = getattr(self, "proxy", None)
        if proxy is not None and hasattr(proxy, "bump"):
            proxy.bump(calls=1, cost=0.0)
        return [
            {
                "content": f"matched {query}",
                "peer_id": "user",
                "session_id": session_id,
                "created_at": _NOW,
            }
        ][:limit]

    def peer_context(
        self,
        workspace: str,
        peer: str,
        *,
        target_peer_id: str | None = None,
        search_query: str | None = None,
        max_conclusions: int | None = None,
    ) -> dict[str, Any]:
        if getattr(self, "fail_tool", False):
            raise RuntimeError("honcho context HTTP 503")
        if hasattr(self, "tool_calls"):
            self.tool_calls.append(
                (
                    "context",
                    workspace,
                    peer,
                    target_peer_id,
                    search_query,
                    max_conclusions,
                )
            )
        proxy = getattr(self, "proxy", None)
        if proxy is not None and hasattr(proxy, "bump"):
            proxy.bump(calls=1, cost=0.0)
        return {
            "peer_id": peer,
            "target_id": target_peer_id or peer,
            "representation": "- uses pnpm",
            "peer_card": ["package manager: pnpm", "assistant codex"],
        }

    def peer_representation(
        self, workspace: str, peer: str, search_query: str, *, search_top_k: int = 10
    ) -> str:
        if getattr(self, "fail_tool", False):
            raise RuntimeError("honcho representation HTTP 503")
        if hasattr(self, "tool_calls"):
            self.tool_calls.append(
                ("representation", workspace, peer, search_query, search_top_k)
            )
        proxy = getattr(self, "proxy", None)
        if proxy is not None and hasattr(proxy, "bump"):
            proxy.bump(calls=1, cost=0.0)
        return f"- {search_query}: uses pnpm"

    def peer_chat(
        self,
        workspace: str,
        peer: str,
        query: str,
        *,
        reasoning_level: str | None = None,
        target_peer_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        if getattr(self, "fail_tool", False):
            raise RuntimeError("honcho chat HTTP 503")
        if hasattr(self, "tool_calls"):
            self.tool_calls.append(
                (
                    "chat",
                    workspace,
                    peer,
                    query,
                    reasoning_level,
                    target_peer_id,
                    session_id,
                )
            )
        proxy = getattr(self, "proxy", None)
        if proxy is not None and hasattr(proxy, "bump"):
            proxy.bump(calls=1, cost=0.0025)
        return f"Answer for {query}: pnpm"
