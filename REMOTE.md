# Opt-in remote v2 adapter — staged, not deployed

Use a distinct server principal per profile. Server stores/authorizes/embeds/searches; no local embedder or content cache. Keep prior local configuration and stores for rollback. Do not upload USER/SOUL/skills/capture/checkpoints. Live enrollment, TLS ingress and deployment require separate authorization.

## Disposable enrollment

Hermes MemoryProvider reads `<hermes_home>/nachos/config.json` during initialize. Setup schema/save hook supports mode, remote_url, remote_secret_ref, remote_timeout_s. Example settings (NOT bearer material):

```json
{"mode":"remote","remote_url":"https://memory.example.invalid","remote_secret_ref":"FIXTURE_TOKEN","remote_timeout_s":10}
```

Provision the synthetic fixture token in that home's regular `.env` as exactly one unquoted `FIXTURE_TOKEN=value` line. No global/process fallback or symlink file. Do not copy live credentials. Token16..4096 URL-safe characters; home trusted/private. Disposable loopback HTTP needs explicit `remote_fixture_http:true` (not in setup UI).

MCP: `MCP_SEMANTIC_STORAGE=remote MCP_SEMANTIC_REMOTE_HOME=/absolute/disposable/home node dist/index.js`. Default/`--storage local` retains existing local tools. Remote never loads the local search implementation and exposes a deliberately distinct tool, not fake compatibility with semantic_* batch/history features.

## Tool contract

Exact owner-alias lookup uses GET `/v2/aliases?key=` with one URL-encoded value, not a path segment. This preserves valid `.`/`..`, literal percent sequences, slashes, plus/space and case exactly through URL parsers. Missing/empty/duplicate/extra query parameters return400. The existing alias-path route remains for ordinary aliases; use query form for arbitrary keys. No key normalization or UUID/custody change.

Both expose `nachos_remote` with `{operation,arguments}`:

| operation | arguments |
|---|---|
| capabilities, stats | {} |
| get, resource, remove | {id:UUID} |
| alias | {key:OWN_ALIAS} |
| put | {key,title,summary,category,body,visibility?:"private"} |
| promote | {id:UUID,visibility:"private"/"team"/"common"} |
| search | {q,limit?:1..100} |
| list, manifest, resources | {limit?:1..100,after?:UUID} |
| multi_put | {items:[{key,title,summary,category,body}],start?:index} |

Private default; promote explicitly to share, immutable owner/UUID. Same aliases across owners remain distinct; shared references use UUID. Pages default25/max100, metadata only, no snapshot/all-page hydration. Search preserves server hybrid ordering; returned cosine rank is not confidence/local threshold parity. Stats count only readable entries, decimal strings, fixed four counts;15s database statement deadline.

Hermes prompt stays static; prefetch and calls reauthorize every request. Non-primary (cron/subagent/flush) cannot mutate. MCP UUID resources are `nachos-remote://entries/{uuid}` with fresh list/read. Revocation/team changes stop fresh disclosure, not erase earlier transcripts.

Unsupported: history/revert/reconciliation/provenance/batch/atomic-batch/idempotency-key, metadata/scope/source/supersedes/atomic fields. No local fallback. Responses/errors sanitized; unknown write outcomes require canonical readback. Multi-put is sequential max25, NOT atomic or exactly-once: returns outcomes, next checkpoint, complete. Prefix commits survive failure. Resume same items/start; canonical own-alias content match avoids another write. Concurrent writers can invalidate observations. Promotion must be reconciled by UUID/visibility after timeout; never blindly retry.

HTTPS origin only, no userinfo/path/query/fragment; all redirects rejected. Request262144B, response32MiB, deadline0.1..30s. Python system DNS resolution is not forcibly cancelled; socket/body deadline is tested. Protect profile homes against hostile writers; not an OS sandbox. No TLS deployment or Windows security claim.

Rollback: stop the remote client, restore the saved local config and restart a fresh instance with local mode. This does not remove remote writes or import them; local store remains unchanged. Full installed multi-profile pilot/import/separate-DB restore is Stage3, not this adapter slice.

Current API/model/retry authority: [server v0.2.0 contract](https://github.com/Nacho-Labs-LLC/nachos-server/blob/v0.2.0/docs/namespace-v2.md); [build, ordered migration and recovery](https://github.com/Nacho-Labs-LLC/nachos-server/blob/v0.2.0/RELEASE.md). These release-tag links become available only after verified publication; source candidates are not published releases. This document is the self-contained client contract, with no private build-package prerequisite.

Use distinct principals for unrelated profiles. Common means authenticated deployment principals, not public/cross-company access. Never infer permission to import employer/family/private memories. Configuration rollback restores prior local config/bytes in a fresh process, not remote data; preserve consistent complete local state including SQLite/WAL. Remote recovery requires a verified backup into another approved empty DB, not forced003 down after writes.
