# Redaction policy — MemROI 1.0.1

Policy: **maximum realism, minimum redaction**. The corpus is the value of
this benchmark; over-cleaning would destroy the task. Exactly two rules were
applied to the published corpus.

## Rule 1 — home-directory username

An absolute path of the form `/home/<username>/...` becomes
`/home/<user>/...`. Only the username segment changes. The rest of the path
structure is preserved byte-for-byte, and `~/` paths are not touched.

The rule is applied synchronously to:

- `sources[*].content`
- `scenarios[*].stages[*].events[*].content`

Event content always mirrors the referenced source content after redaction.

## Rule 2 — real live secrets

If a real live secret is found, its **value** becomes `<secret>`, and the
credential must be rotated before publication. Verified placeholders such as
`[SECRET]`, `***`, `[REDACTED]` and `[LONG_IDENTIFIER]` are never modified.

The 1.0.0 release scan (`tools/redaction_map.json`, unchanged in the 1.0.1 patch) found no live secret
values (rule `live_secret`: 0 occurrences); the home-username rule
recorded 1120 occurrences. The only pattern-shaped matches were
environment-variable names inside a code transcript; no replacement was
made for them. `tools/redaction_map.json` contains no original values.

## What is deliberately NOT redacted

- paths other than the username segment;
- internal session, request and message ids;
- provider calls, errors, corrupted/truncated tool calls;
- long contexts, vision/image and web_search fragments;
- technical names (`Groq`, `NeMo`, `TitaNet`, `audiople`, `Niches`);
- synthetic template text — not a real case;
- the author's own project material — consent confirmed (specific cases
  and their basis are recorded in `DATA_PROVENANCE.md`, not here);
- the author's own email and IP fragments — consent confirmed.

No third-party name lists, client lists or case lists appear in the rules.
There is no context-level scrubbing.

## Hash recomputation

After replacement, the following were recomputed deterministically:

1. `source_ranges[*].rows_sha256` from the redacted source rows;
2. `corpus["sha256"]` as the canonical digest of the corpus without `sha256`;
3. the pinned file digests: `FROZEN_HASHES` in
   `tests/test_session_action_runner.py`, refreshed and checked with
   `tools/check_data.py` (see `DATA_PROVENANCE.md`).

## Verification

```bash
rg -n '/home/[[:alpha:]]+/' .    # inspect; the original username must not appear
```

If a real live secret is ever discovered before publication: stop, rotate,
record file/line/variable name (never the value) and regenerate the corpus.
