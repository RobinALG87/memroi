# MnemoCore (`mnemocore`)

`mnemocore` runs [MnemoCore](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)
(`RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory`, MIT, zero runtime
dependencies, Python 3.10+ stdlib only) locally as a single-file SQLite memory
engine using its shipped read-only stdio MCP server (`mnemocore-mcp`).

## Pin & setup

- **Package pin:** `mnemocore==7.5.0` (git tag `v7.5.0`, commit
  `3135ce04f3fbceca92b5c34380876608e3f0d084`)
- **Optional extra:** `pip install '.[mnemocore]'`
- **No external services:** runs completely locally with zero Docker
  containers, zero daemon processes, zero LLM calls, and zero paid embedding
  calls (`embedder=None`, `semantic_weight=0.0`).
- **Config template:** `configs/mnemocore.json`
- **Scenario config:** `configs/scenarios/all-mnemocore.json`

## Shipped wiring (`v7.5.0`)

- **MCP surface:** `V3StdioMCPServer.open(db_path, scope=scope, allow_write=False, allow_export=False)`
  (`src/mnemocore/mcp/v3_stdio.py:1298-1312`), which wraps `AgentMemory` +
  `ScopedProjectionStore.for_main_db(..., read_only=True)` +
  `HybridMemoryRuntime(..., decay=DecayConfig.kind_aware())`.
- **Exposed read-only probe tools (11, verbatim from `server.list_tools()`):**
  `memory_search`, `memory_get`, `memory_history`, `memory_stats`,
  `memory_verify`, `memory_manifest`, `memory_blocks_list`,
  `memory_compile_cache_context`, `memory_trace_downstream`,
  `memory_observe_inputs`, `memory_relation_timeline`
  (`v3_stdio.py:151-165, 365-700`). Write tools are hard-blocked inside
  `V3StdioMCPServer` itself (`allow_write=False`).
- **Tool cap:** `DEFAULT_MEMORY_TOOL_MAX_CALLS = 8` per probe via
  `CallableMemoryTools`.

## Declared deviations

1. **No lifecycle hook plugin:** MnemoCore ships no auto-capture or
   `SessionStart` injection hook (`integrations/README.md`). Accordingly,
   `recall()` returns an empty `MemoryContext` (tool-backed MCP-only, mirroring
   `graphiti`).
2. **Programmatic ingest without LLM extraction or synthetic `supersede()`:**
   During harness ingest, each segment's dialogue and compact tool-event lines
   are appended verbatim via `SyncAgentMemory.remember(..., kind="observation")`
   (`MemoryKind.OBSERVATION`) with `--admission off` (shipped default, `v3_stdio.py:2219`). Because
   `remember()` is pure append (`sqlite_writes.py:491-710`), overwritten facts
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
