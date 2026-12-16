# LangMem arm (`langmem`)

LangChain LangMem in-process. Pins (`pyproject.toml`, extra `langmem`):
`langmem==0.0.30`, `openai==2.6.1`, `orjson` (unpinned in the extra).
Install: `pip install '.[langmem]'`. Sidecar template: `configs/langmem.json`;
backend: `harness/langmem_backend.py`.

Shipped limits (`configs/langmem.json`): `max_manager_calls_per_family` 240,
`max_manager_calls_per_run` 2000, `timeout_s` 300, `manager_max_retries` 0,
`search_max_retries` 2. The background manager uses the fixed
`("memories",)` namespace; the scenario `top_k=8` is not applied to search
(the shipped default limit, 10, applies).

The details below were moved from `README.md` in the documentation
overhaul. Dated observations are dated; upstream `trustcall` references
name the module, class, or node (for example `_base.py`,
`_ExtractUpdates.invoke`, `_Patch.invoke`, `PatchFunctionErrors`), not
line numbers: the installed trustcall version was not pinned in this
repository's environment at the time of the move, so line numbers are
not reproduced.

LangChain LangMem in-process: the background memory manager
(`create_memory_store_manager`, background-quickstart wiring: fixed
`("memories",)` namespace, every other factory argument at its shipped
default) reads each finished turn into an indexed `InMemoryStore`, and
the probe injects the `store.search` hits (shipped default limit 10;
the scenario `top_k=8` is not applied) (`configs/langmem.json`). Its LLM
and embedding calls go through their own `/langmem/` gateway route, which
meters them and sets the run's `memory_reasoning_effort` on every chat
call. The route changes two requests and, when a request has no
`prompt_cache_key`, adds a run-scoped one (the gateway's mechanism for every
gateway route); all are declared in the manifest and flagged per row in the
ledger: a forced `tool_choice` is sent as `auto`
(dated live probe, 2026-12-13: the upstream muse-ember-1.1 at
https://api.meta.ai/v1 answered HTTP 400 to `required`, and its error says
only `auto` is supported; a named `tool_choice` was not tested;
`tool_choice_rewritten`), and `encoding_format` `base64` is sent as `float`
(the local embedder accepts only `float`). A forced tool call sent as `auto`
can come back as text; it is re-asked with the same request, up to two
times; each re-ask is one metered generation (`required_tool_call_reasked`;
every reply without the call counts in `required_tool_call_missing`).
429 and 500/502/503/504 answers are retried on the LLM leg only, on the
shared benchmark quota, not as product behaviour (429 up to 6 retries;
overload up to 5 retries on exponential pauses from a 2 s base —
2, 4, 8, 16, 32 s — honouring a valid `Retry-After`, capped at 60 s).
The chat client keeps the
openai SDK's default retries (`max_retries` is not overridden; the SDK
retries twice): each attempt is one request through the route and one
ledger row. A generation is one chat-model call, so `llm_extra_attempts`
(the route's LLM ledger rows minus the arm's generations) counts the
attempts beyond one per generation; it changes no flag. The embedding leg's
SDK retries are not counted. The route gives up min(30 s, a quarter of the
client's timeout) before the client's timeout, so the client never abandons
a request the route still holds. An upstream answer that arrives after the route's
deadline is not read, and its usage is not ledgered; the route writes that
request as a row with `upstream_status` 0 and no usage. Such rows (the
route's own timeout, a connection failure, or a deadline reached before the
request was sent) are counted in
`route_unanswered_calls` and, as every failed LLM call of every route, in
`extraction_upstream_failures`. A forwarded terminal such row — the request
was sent upstream and no answer came back, marked `upstream_unanswered` in
the ledger — also counts in `extraction_unanswered_calls` (the runner's
per-arm delta of the proxy counter over memory routes; the `/runner/`
agent leg is excluded, since `cost_complete` is about memory cost) and
makes the arm's cost incomplete (`cost_complete=false` in the summary): the
provider may have charged for it, so the recorded cost is a lower bound.
Rows the route itself refused (`rejected_auth`/`rejected_stream`) and
deadline-before-send rows count in neither, and absorbed 429/overload
retries are pending rows that never carry status 0. Bundles without the
metric fall back to scanning the arm's own proxy ledger; with no
attributable ledger the count is unknown (`null`), not clean. A retry by
the SDK after such a row is a new request: its answer is metered, the
abandoned request's cost is not recorded — and this holds for every route,
not only LangMem: a forwarded terminal status-0 row on any memory route
flips that arm's `cost_complete` the same way.
Failure rule: a generation that raises, and a failed store write, fail the
round and the family unless the failure is recovered. A failure in
trustcall's `extract_updates` node is recovered by a later success in that
node: trustcall runs that node again after an error, with a "Fix the validation
error" message (`_ExtractUpdates.invoke` in trustcall's `_base.py`;
`validate_or_retry` routes the turn back), so that success is a
retry of the same task. An exception in trustcall's `extract` node leaves the
turn: the
harness runs the turn again only for transient errors (`_is_transient`), up
to `manager_max_retries` re-runs (`LangMemBackend._process`); the shipped
`configs/langmem.json` sets that to 0, so no turn is re-run and the round
fails. A failure in trustcall's `patch` node is not recovered: `_Patch.invoke`
(in trustcall's `_base.py`) swallows the exception and ends the branch,
so the fixable call is lost. A failed store write of the completed try fails
the round; one from an earlier try is superseded when the turn runs again and
completes (`store_put_failures` still counts it).
A generation the arm's call budget refuses sends no request: it is a failed
generation of its node that no later generation settles, and the round fails
with `BudgetExceeded` (the probe's status is `budget_exceeded`). It is counted
in `budget_refused_generations` and in `unrecovered_generation_failures`, not
in `failed_generations`, since no call was made.
Invalid tool calls: trustcall repairs a validation error in its patch node
with `PatchFunctionErrors` (bound under a forced choice
in trustcall's `_base.py` and applied there). The re-asks cover that node.
If the provider answers it with text, nothing is patched, and trustcall reads
`tool_call_id` from a state that lacks it (trustcall's `_base.py`:
AttributeError; ExtractionState has no tool_call_id). That AttributeError occurs
only when a patch-node answer carries no tool call, which a provider that
honours `required` does not return. The round fails, and its message counts
the forced calls still missing after the re-asks (`required_tool_call_unrecovered`).
Counters: `failed_generations` (every failure), `recovered_generation_failures`,
`unrecovered_generation_failures`, `store_put_failures`. Counted, not failed:
`length_truncations`, `empty_responses`, `empty_extractions`, and
`trustcall_drop_warnings`, which counts WARNING/ERROR records on trustcall's
`extraction` logger (one lost tool call can log several records), not
dropped tool calls.
