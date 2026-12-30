# MnemoCore (`mnemocore`)

`mnemocore` runs [MnemoCore](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)
(`RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory`, MIT, zero runtime
dependencies, Python 3.10+ stdlib only) locally as a single-file SQLite memory
engine using its shipped read-only stdio MCP server (`mnemocore-mcp`).

## Pin & setup

- **Package pin:** `mnemocore==8.4.0` (git tag `v8.4.0`, commit
  `c6189d872a0a6da39d497a547aacb10e94cbe41c`)
- **Optional extra:** `pip install '.[mnemocore]'`
- **No external services:** runs completely locally with zero Docker
  containers, zero daemon processes, zero LLM calls, and zero paid embedding
  calls (`embedder=None`, `semantic_weight=0.0`).
- **Config template:** `configs/mnemocore.json`
- **Scenario config:** `configs/scenarios/all-mnemocore.json`

## Shipped wiring (`v8.4.0`)

- **MCP surface:** `V3StdioMCPServer.open(db_path, scope=scope, allow_write=False, allow_export=False)`
  (`src/mnemocore/mcp/v3_stdio.py:1841-1865`), which wraps `AgentMemory` +
  `ScopedProjectionStore.for_main_db(..., read_only=True)` +
  `HybridMemoryRuntime(..., decay=DecayConfig.kind_aware())` (`min_factor=0.9`,
  `src/mnemocore/hybrid/retrieval.py:719,736`; `enable_ppr=False`,
  `src/mnemocore/hybrid/runtime.py:935,1043`; empty date-period fallback via
  `_recall_all_dates`, `runtime.py:1409`).
- **Exposed read-only probe tools (3 default core tools, verbatim from `server.list_tools()`):**
  `memory_search`, `memory_get`, `memory_history` (`DEFAULT_TOOL_SET = "core"`,
  `v3_stdio.py:222`; all 11 read-only tools remain in `READ_ONLY_TOOL_NAMES` at
  `v3_stdio.py:189`). Write tools are hard-blocked inside `V3StdioMCPServer`
  itself (`allow_write=False`).
- **Default v8.4.0 response settings:** `response_format="compact"`
  (`v3_stdio.py:340`), `max_total_chars=6_000` with match-centered distinct
  excerpts (`v3_stdio.py:345`, `src/mnemocore/hybrid/snippets.py`),
  `MAX_CALLER_TOTAL_CHARS = 12_000` clamping caller overrides above `12_000` or
  `0` (`v3_stdio.py:349, 2063-2069`), and `DEFAULT_GUARANTEE_TOP = 5`
  (`v3_stdio.py:351`), `memory_get` paging at `DEFAULT_GET_CHARS = 12_000`
  (`v3_stdio.py:355, 2198`), and `later_related=2`
  (`src/mnemocore/hybrid/later.py:39`, `_MAX_ACTIVE_QUERIES = 16` at `:55`).
  For compact `memory_search` calls, the in-process adapter now calls
  `await server.render_compact_search(payload)` (`v3_stdio.py:1947`) — the exact
  same framed plain-text renderer invoked by stdio `handle_message()`
  (`v3_stdio.py:2880-2899`), removing the previous in-process JSON serialization
  deviation (`response_format="full"` and all other tools remain JSON, matching
  stdio).
- **Tool cap:** `DEFAULT_MEMORY_TOOL_MAX_CALLS = 8` per probe via
  `CallableMemoryTools`.

## Declared deviations

1. **Tool-backed MCP-only:** MnemoCore ships no auto-capture plugin (only an
   opt-in `mnemocore-v3 recall-hook` template in `integrations/README.md`).
   Accordingly, `recall()` returns an empty `MemoryContext` (tool-backed
   MCP-only, mirroring `graphiti`).
2. **Programmatic ingest without LLM extraction or synthetic `supersede()`:**
   During harness ingest, each segment's dialogue and compact tool-event lines
   are appended verbatim via `SyncAgentMemory.remember(..., kind="observation")`
   (`MemoryKind.OBSERVATION`) with `--admission off` (shipped default, `v3_stdio.py:2900-2903`). Because
   `remember()` is pure append (`sqlite_writes.py:491-709`), overwritten facts
   remain active observations unless superseded by a caller. We deliberately do
   not add an LLM extractor or synthetic `supersede()` heuristics.
3. **Timestamps:** Recorded message epoch timestamps (when present) are passed
   as ISO-8601 UTC `observed_at` and `valid_from`; omitted on logical-clock
   families (`drop_timestamps=True`).
4. **Chunking over `MAX_CONTENT_LENGTH`:** Messages exceeding MnemoCore's
   shipped `MAX_CONTENT_LENGTH = 100_000` (`models.py:20`) are split
   sequentially into ordered chunks so no text is silently dropped.
5. **Cost status:** Zero LLM or embedding spend. `memory_cost_status` stays
   `"not_applicable"` with `memory_cost_usd` omitted so `run_summary.py`
   reports `cost_complete=True` and `comparable=True` identically to
   `sqlite_fts5`.
6. **Store retention:** One SQLite DB per family under `work_dir`, obeying
   global `KEEP_STORE_DEFAULT = "always"`.

## Local verification

```bash
python3 -m pytest tests/test_mnemocore_backend.py -q
python3 -m compileall -q harness tools examples/mini-15-rounds
python3 tools/check_data.py
```
