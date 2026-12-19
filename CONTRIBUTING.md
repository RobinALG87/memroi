# Contributing to MemROI

MemROI measures memory systems for coding agents. The people best placed
to check it are the developers of those systems, and their reports are
the main way the benchmark gets better. This file says how to report a
problem, how to send a fix for your own arm, and what happens to the
results afterwards. (The public runs dataset
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark),
revision `v9-season1`, and its leaderboard snapshot are published;
formal season artifacts and the full governance model remain the
target model in `GOVERNANCE.md`.)

Disclosure: the maintainer also develops LedgerMind, one of the arms
(`GOVERNANCE.md`, "Conflict of interest"). Everything below applies to
LedgerMind exactly as to every other arm.

## Reporting a problem

Open an issue with one of the forms (Issues → New issue):

| Form | Use it when |
| --- | --- |
| Arm setup bug | A memory system is not run the way its developer ships it: wrong default, missing shipped feature, wrong version, wrong wiring. |
| Harness bug | MemROI's own code is wrong: runner, simulator, judge, budget guard, metering, pricing, verifier, cycle driver. |
| Scoring or rubric dispute | A field was scored wrong, or the gold answer is wrong. |
| Bias report | The benchmark favours or handicaps an arm, including LedgerMind. |

A report is easiest to act on when it names the arm, the bundle (a local
bundle path, or a bundle id from `docs/bundle-digests.json`), the probe id
and field where it applies, and expected vs got. Security problems (a
leaked key, private data in a bundle) go privately, as `SECURITY.md`
says.

## How arms are configured

- **As shipped.** Each arm runs its product the way the developer ships
  it: shipped defaults, shipped features (a reranker, a background
  "dream", plugin instructions), shipped limits. MemROI does not add
  features a product lacks and does not remove features it has. There is
  no benchmark cap on what a memory injects; only the `sqlite_fts5`
  baseline, which has no developer of its own, keeps a 4096-token
  injection budget.
- **Shared models.** Every arm uses the same generation model, agent
  loop, budget guard, and metering boundary, and products that use a
  reranker or embeddings get the shared local services, so no arm wins
  by a bigger model. Declared differences remain: only the `sqlite_fts5`
  baseline has a fixed 4096-token injection budget, and tool-backed arms
  expose read-only search tools during a probe while auto-inject arms
  recall once per probe. Exceptions are declared per arm.
- **Local only.** Every arm runs locally or self-hosted. Cloud versions
  of a product are not measured.
- **Product bugs are not patched.** If the product itself has a bug, it
  stays in the measurement and belongs upstream. Once a release fixes
  it, send a PR that bumps the pin.
- **Harness bugs are fixed.** If MemROI itself breaks a shipped default
  (for example a run is shorter than a real session and a timer never
  fires), that is our bug and we compensate for it.
- **Every deviation is declared.** Anything that differs from the
  shipped product is listed in the arm's `deviations[]` in the run
  manifest and in the arm's backend module.

The per-arm live scenario configs in `configs/scenarios/` follow the
file names, not the arm ids, where they differ: `mem0_oss` runs from
`all-mem0.json` and `claude_mem` from `all-claude-mem.json` (the
baselines block is `all-baselines.json`; the rest are `all-<arm>.json`).
`mini.json` and `all.json` cover six arms (the three built-ins plus
`mem0_oss`, `ledgermind`, `reme`), not all fifteen.

## Sending a fix for an arm

1. Fork the repository and branch from `main`.
2. Change only your arm: `configs/<arm>.json` and/or
   `harness/<arm>_backend.py` (plus its `*_server.py` helper if it has
   one). A version bump changes the pin and, where the config has one,
   the digest.
3. In the PR description, cite the upstream evidence for the shipped
   behaviour: a file and line at a tag or commit, or the official docs.
   "It scores better" is not evidence; "this is the default in release
   X" is.
4. Add or adjust a deterministic offline test (no network) for the new
   behaviour.
5. Run the checks below and sign off the commit (DCO).

A fix is reviewed against the rules above, not against its effect on
the score.

## What happens to published results

- A merged fix changes `main`. Published results are updated only
  together with a new benchmark version / deliberate reissue of a
  revision. Benchmark **1.0.1** (2026-12-17) reissued revision
  `v9-season1` in place after the Honcho adapter fix and a 5-repeat
  re-run; the scoring/rubric rules did not change, and earlier
  `docs/bundle-digests.json` entries remain append-only history
  (`GOVERNANCE.md`, "Seasons and the rulebook" — the season-artifact
  parts remain a target model; no season artifacts are published yet).
- The public leaderboard Space
  [`memroi/memroi-leaderboard`](https://huggingface.co/spaces/memroi/memroi-leaderboard)
  is display-only: it is updated only together with a new dataset
  revision or a new benchmark version, from derived display copies in
  `spaces/leaderboard/data/leaderboard.json` / `.csv` with the unused
  provider-reported cost fields omitted, and it never recomputes
  results. The canonical copies in the dataset remain the source and
  do not match the Space copies by sha256; the Space copies' sha256
  values are pinned in `tests/test_leaderboard_space.py`
  (`EXPECTED_SHA256`). For a future revision, derive each Space copy
  from the canonical file by deleting the provider-reported cost
  fields (`cost_usd_mean`, `cost_usd_min`, `cost_usd_max`,
  `cost_usd_per_repeat`, `cost_agent_usd_mean`, `cost_judge_usd_mean`,
  `memory_cost_usd_mean`, `memory_cost_usd_per_repeat`,
  `cost_per_correct_field_usd` in JSON; the same subset present in
  CSV) while preserving the file formats, keeping
  `memory_cost_status`, and update the pinned hashes.
- For future releases the same logic applies: the affected arm is
  rerun with the same number of runs as the other arms, its new
  bundles and digests are published under a new dataset tag or a
  deliberate reissue, and the
  next leaderboard release lists the new row with the tag it came
  from. The old row stays in history.
- A fix to the rubric or the gold answers is a new protocol version,
  and every arm is rerun under it.
- A harness fix that affects several arms is handled the same way: every
  affected arm is rerun for the next release.

## Reproducing a result

Anyone can reproduce a result from its published bundle: download it
from `memroi/memroi-benchmark` (revision `v9-season1`) or take a local
bundle, then verify it (see "Verifying and reproducing a run" in
`README.md`). Under the target governance model, an independent
reproduction by someone other than the submitter is what moves an arm
from Silver to Gold (`GOVERNANCE.md`, "Submissions and trust tiers") —
publication alone does not assign a tier. To share a reproduction,
open a pull-request upload to the dataset (for example
`hf upload memroi/memroi-benchmark <path> --repo-type dataset --revision v9-season1 --create-pr`)
or publish a dataset of your own, and open an issue that links it; a
local bundle you produced also works.

## Rules for code changes

- Scoring stays deterministic first: typed assertion rules over recorded
  action fields. The semantic judge only reviews literally incorrect
  `closed_literal` fields and can only upgrade them; its verdicts are
  stored in the bundle and re-applied by the audit.
- Gold (`expected`, plus probe-level `forbidden` guard values) is used
  only by the scorer. The provider
  and the memory systems never see rubric gold, probe answers, or future
  evidence; probe steps are read-only and their answers are never
  ingested.
- No privileged paths: every arm uses the same agent model, prompt,
  budget guard, metering boundary, and attempt policy.
- Offline by default: live calls require `mode: live`, `allow_live`, a
  model, a positive budget cap, and `max_calls`. Tests never call a
  network. Offline/mock results are labelled self-tests (`self_test:
  true` / `task_derived: true` where applicable), never presented as
  accuracy.
- No credentials, local paths, or secrets in code, configs, or bundle
  output. API keys come from the environment variable named by
  `api_key_env` or from the file named by `provider_token_file`.
- Keep product-specific code out of the harness core: it belongs in the
  arm's own backend module.
- Hooks are declared configuration, not protocol: a scenario `hooks_file`
  is pinned in the manifest (`harness/hooks.py`); undeclared hooks are
  an undisclosed deviation.
- Published bundle digests live in `docs/bundle-digests.json` (104
  entries, append-only).

## Checklist for a pull request

- [ ] Same corpus/rubric digests as the published files
      (pinned in `tests/test_session_action_runner.py`).
- [ ] New behaviour has a deterministic offline test:
      `python3 -m pytest tests/ -q` green (`pytest` is installed
      separately; it is not part of the project extras).
- [ ] `python3 -m compileall -q harness tools examples/mini-15-rounds`.
- [ ] `python3 tools/check_data.py` passes and the corpus/rubric
      digests still match `FROZEN_HASHES`.
- [ ] Bundles still verify (`tools/audit_bundle.py`).
- [ ] Documentation links resolve (`docs/README.md` is the index).
- [ ] No stale project-version references in docs/CHANGELOG (the
      benchmark version is 1.2.0; external product pins are not
      project versions).
- [ ] Deviations from the shipped product are declared.
- [ ] `CHANGELOG.md` entry under the current version heading.

## Developer Certificate of Origin

All commits must be signed off:

```
git commit -s -m "description"
```

This adds `Signed-off-by: Name <email>` and certifies DCO 1.1: you
authored the contribution or otherwise have the right to submit it under
Apache-2.0. There is no CLA. Inbound and outbound licenses are both
Apache-2.0 for code.

Documentation changes must keep the neutral tone and the disclosed
conflict of interest in `GOVERNANCE.md`.
