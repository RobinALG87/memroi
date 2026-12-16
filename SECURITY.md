# Security policy

## Reporting

Report vulnerabilities privately via GitHub Security Advisories:
<https://github.com/sl4m3/memroi/security/advisories/new>. Do not open a
public issue for a private-data or credential problem, and do not paste
credentials into any report. Include reproduction steps and the
affected file. Expected response: acknowledgement within a week.

## NEVER commit

- API keys, tokens, passwords, session cookies;
- `.env` files, local configuration with credentials;
- private keys or certificate material;
- the private source corpus or unpublished run artifacts;
- local absolute paths identifying the author's account.

The published corpus digests are pinned in
`tests/test_session_action_runner.py` (`FROZEN_HASHES`); any byte change
fails the suite. Before publication, scan every corpus string for
key-shaped live secrets and for the original username. Verified
placeholders (`[SECRET]`, `***`, `[REDACTED]`, `[LONG_IDENTIFIER]`) are
allowed; a real key-shaped value must never be published.

## Rotation

If a live secret is found in any published file: treat it as compromised,
rotate it with the provider, replace the value with `<secret>`, regenerate
hashes and publish a new release. Never edit the value in place without
updating the digests (`tools/check_data.py` / `FROZEN_HASHES`) and
`DATA_PROVENANCE.md`.

## Supply chain

The harness core (`pyproject.toml`, `dependencies = []`) uses only the
Python standard library. Memory arms add optional extras (`mem0`,
`memobase`, `langmem`, `graphiti`), pinned container images, binaries,
and plugins per `configs/<arm>.json` (digest-pinned where the arm
supports it, and checked at arm start where the backend does so — for
example the Supermemory server binary digest). One file is vendored:
the Letta dream prompt under `harness/vendor/`. Hook scripts declared
via a scenario's `hooks_file` are trusted operator code with no
sandbox (`harness/hooks.py`). See `THIRD_PARTY_NOTICES.md` for the
component registry.

Live keys and tokens belong only in local `.env` files or the token
file named by a run config's `provider_token_file`, never in reports
or bundles. External memory systems run as separate local services or
in-process extras as documented per arm; each carries its own license
as recorded in `THIRD_PARTY_NOTICES.md`.
