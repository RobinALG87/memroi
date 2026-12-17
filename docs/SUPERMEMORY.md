# Supermemory arm (`supermemory`)

Supermemory Local: server `0.0.9` (per-platform `binary_sha256` in
`configs/supermemory.json`) plus the official `codex-supermemory` plugin
`1.2.1` (tarball sha256 `e15201e2...` in the same config, unpacked into
`SUPERMEMORY_PLUGIN_ROOT`). Sidecar template: `configs/supermemory.json`;
backend: `harness/supermemory_backend.py`.

Supermemory Local (`supermemory-server` 0.0.9, pinned by version and
sha256) with the official `codex-supermemory` plugin
(1.2.1, pinned hook digests) talking to it over local REST v5: the
plugin's own Stop hook saves each turn, `SessionStart` and
`UserPromptSubmit` (`recall.js`) auto-inject profile + clipped previews,
and the agent gets read-only `search_memory` (`POST /ns/{containerTag}/search`,
unclipped hybrid results). The stage barrier reads the family's session
document and exits when `status=done` and `dreamingStatus=done` hold
steady for `max(settle_s, poll_interval_s)`, or holds the fixed
`stage_deadline_s` (1800 s) window when `dreamingStatus` is absent (see
the stage rules below); each probe reads the plugin's SessionStart
profile and UserPromptSubmit recall in a fresh session
(`configs/supermemory.json`). The server's memory model is the
run's model through the metering proxy, with `memory_reasoning_effort`;
embeddings are the server's built-in local model. No cloud service is
used.

The `supermemory` arm runs Supermemory Local, the developer's
self-hosted server, and the plugin's own hook scripts with `node`.
Nothing is installed into your real `~/.codex` and no Supermemory
account or cloud key is needed. Each run starts one server on
`127.0.0.1` with a fresh data directory under the run's output folder;
each scenario family gets its own throwaway `HOME` with the plugin's
`~/.codex/supermemory.json` (installer defaults plus `baseUrl` and
`apiVersion: "v5"`, as the plugin README's "Configure local REST"
says) and its own container tag, so families never read each other's
memory. Writes go only to that canonical container; the plugin's reads
also consult legacy tags derived from the git-root cwd path, which the
harness keeps empty (unique per-family cwd with git discovery ceiled
at the run workdir) — still use a dedicated Supermemory account/key
whenever the plugin is pointed at any non-local or shared server.

1. Install Supermemory Local 0.0.9 from the release binary only:
   download `supermemory-server-<platform>` from the `server-v0.0.9`
   release on GitHub, place it at `~/.supermemory/bin/supermemory-server`
   (or point `SUPERMEMORY_SERVER_BIN` at it), and verify its sha256
   against `server.binary_sha256` for your platform in
   `configs/supermemory.json`. The binary's sha256 is pinned per
   platform there, so another version fails at server start
   (`verify_binary` checks the pin when the local server starts). Do
   not use an installer script piped into a shell or the `npx` local
   command: they do not go through the pinned-digest check this
   benchmark relies on.
2. Unpack the pinned plugin release into `SUPERMEMORY_PLUGIN_ROOT` and
   keep the tarball next to it (its digest is checked):

   ```bash
   export SUPERMEMORY_PLUGIN_ROOT="${SUPERMEMORY_PLUGIN_ROOT:-$HOME/codex-supermemory-1.2.1}"
   mkdir -p "$SUPERMEMORY_PLUGIN_ROOT" && cd "$SUPERMEMORY_PLUGIN_ROOT"
   npm pack codex-supermemory@1.2.1
   tar xzf codex-supermemory-1.2.1.tgz --strip-components=1
   ```

3. The memory model uses the run's own provider key (`MODEL_API_KEY`
   or the provider token file), through the metering proxy. The server's built-in
   embedding model downloads once into `SUPERMEMORY_MODEL_CACHE_DIR`
   (default `~/.supermemory/models`) on the first run.
4. Run `python3 tools/run_session_baselines.py --config configs/scenarios/all-supermemory.json`.

The server prints its own API key when it starts; memroi reads it from
that banner, keeps it in memory only and redacts it from the server
log.

One server serves every family of the arm, and the families run in
parallel. Two of the server's own knobs are set for that case:
`server.ingest_concurrency` = 12 (`SUPERMEMORY_INGEST_CONCURRENCY`,
vendor default 2) and `server.embedding_ram_limit` = `"2gb"`
(`SUPERMEMORY_EMBEDDING_RAM_LIMIT`, vendor default `1gb`). The vendor
defaults are sized for one user; 12 independent families share this
server, and a server per family does not fit the machine's RAM. The
server's own startup log names `SUPERMEMORY_EMBEDDING_RAM_LIMIT` as the
setting to change. A key that is absent from the config sets nothing,
so the vendor default applies. The ingest slot timeout
(`SUPERMEMORY_INGEST_SLOT_TIMEOUT_MS`, 45 min), the embedding pool and
the embedding model keep their vendor defaults. The run manifest
records the set values, the vendor defaults and the reason.

Stage rules. Each Codex turn fires one Stop, a single POST with the
plugin's own 25 s timeout and no retry inside the plugin. The plugin
moves its cursor only when the server accepts the POST, so an unsaved
delta is resent by the next Stop. At the end of a stage one extra Stop
of the same turn is sent only when the last Stop left its delta unsaved;
it stands in for the user's next Stop. The plugin's flush.js always exits
0 and swallows its own exceptions, so a plugin failure shows up as a POST
that was not saved (the cursor did not move); the next Stop resends it (at
the stage's end, the extra Stop does), and the family fails only if the rows
stay unsaved after the extra Stop. The harness keeps a safety net of its own:
a hook process that exits non-zero, times out or prints output that is not a
JSON object fails the family at once, whatever the cursor did. An empty delta
(everything was `<private>`) is
normal. Supermemory 0.0.9's v3 document GET reads top-level `status` and
`dreamingStatus` (`GET /v3/documents/{id}?namespace={containerTag}`), so
each stage polls the session document every `poll_interval_s` and exits
early once `status=done` and `dreamingStatus=done` hold steady for
`max(settle_s, poll_interval_s)`, or immediately on `status=failed`; when
`dreamingStatus` is absent (legacy v5 shape), the window is held to
`min(last Stop + stage_deadline_s (1800 s), barrier start +
barrier_timeout_s)`. Supermemory 0.0.9 can report `dreamingStatus` as done
before its queued memory-agent revisions finish: under the 12-family
parallel load the memory agent timed out repeatedly and document
chunks/memories lagged behind later turns, so a probe reads whatever
processed memory exists at probe time. Each poll first checks that the
server process is alive; a dead process fails the family at once. A read
that fails with the server alive (timeout, connection error, 5xx,
unreadable body or no `status`/`system.status`) is counted in
`status_poll_failures` and the next poll reads again; inside the window
such failures never fail the family. An empty `system.status` is unreadable
too: the plugin accepts only its listed statuses (codex-supermemory 1.2.1,
`dist/hooks/flush.js` ~6817), and none is empty. The end-of-window read
must answer: it is retried every poll for at most 120 s
(`FINAL_READ_GRACE_S`) after the window's end, and if no read answers
within that time with the server alive, the family fails. The last attempt
may wait one read timeout (`status_timeout_s`, 30 s by default) for its
answer, so the barrier ends at the latest 120 s plus one read timeout after
the window's end.
The probe's UserPromptSubmit has a 75 s
harness timeout, above the plugin's own 60 s recall timeout. The recall
block ends with a hint naming the plugin's `search_memory` tool, which
the harness exposes as a read-only agent tool backed by Supermemory
Local REST v5 (`POST /ns/{containerTag}/search`, `searchMode="hybrid"`,
unclipped results, capped at 8 calls per probe).

Each stage row and the arm totals count `documents_done` (status `done`
in the barrier's final read), `documents_failed` (`failed`) and
`documents_unfinished` (any other status): one outcome per stage. The
`capture_missing` counter counts every Stop whose delta was not
delivered, including a delta that the next Stop recovered. A document's
product result (done, failed or unfinished) is not an error: the probe
reads whatever memory exists. A family fails at once on a harness error:
a dead server process, a refused status (401/403), a document missing
after a saved Stop (404), any other answer outside 2xx and 5xx (a 4xx, or a
redirect the client did not follow), or a hook process that exits non-zero or
times out. The end-of-window read also fails the family when no
read answers within 120 s plus one read timeout with the server alive. A status
read that fails with the server
alive is counted in `status_poll_failures` (also in the arm totals) and the
next poll reads again; inside the window such failures never fail the family.
A POST that stays unsaved after the extra Stop also fails the family.
