# Nachos Architecture

Nachos is two Hermes plugins that share one local store.

## Memory provider

Two tiers, not three:

1. **Manifest** — a table of contents (`title — summary`, grouped by category) injected into the system prompt every turn. Scales with entry *count*, never truncates an entry, never omits one. This is the only thing injected unprompted.
2. **Recall** — `nachos_memory_recall` / `nachos_memory_put` / `nachos_memory_remove` tools. The agent reads the manifest and decides for itself when to pull a full entry.

There is no speculative prefetch tier. An earlier version auto-injected ranked entry bodies every turn; it was removed because it only ranked on title+summary text (a weak signal), it cost a fixed context budget on every turn regardless of relevance, and there was no way to confirm it was ever used. The actual fix for "the agent doesn't know to recall something" is a better summary, enforced two ways:

- **Write-time gate** (`nachos_core/quality.py`, called from `nachos_memory_put`): rejects empty, placeholder, or too-short summaries and bodies before they ever land in the store.
- **Periodic audit** (`tools/correct_summaries.py`): runs the same heuristic over the whole store on a cadence you control; only entries it flags cost an LLM call to rewrite.

Storage is a local seam: SQLite (default, stdlib) or a hand-editable flat-file (`nachos_core/store/`). No network call, no LLM, anywhere in the request hot path.

## Context engine

Zone-based compaction instead of one binary "compress now" check. Utilization maps to a zone, each zone picks a graded action:

| Zone | Utilization | Action | LLM? |
|---|---|---|---|
| green | below 60% | none | no |
| yellow | 60–75% | prune old tool results | no |
| orange | 75–85% | slide the window (tool-call pairs kept intact) | no |
| red | 85–95% | slide + delegate summarization to Hermes' built-in compressor | yes |
| critical | 95%+ | emergency: aggressive slide + summarize | yes |

Every destructive action — not just red/critical — snapshots the full message list first (gzipped, rotated, under `<hermes_home>/nachos/snapshots/`) and archives the specific content it drops into the *same* memory store, category `compaction-archive`. Dropped content stays recallable via `nachos_memory_recall` instead of vanishing.

The engine self-derives its compaction trigger from the `proactive_prune` zone boundary (0.60) at `update_model()` time — it does not wait on an external caller to hand it a budget, and it does not derive from a later zone boundary, which would silently skip the cheaper zones.

## Recurring hygiene

`compaction-archive` entries are auto-generated, uncurated, and — now that the cheap zones actually fire — numerous. The manifest's "never omit an entry" rule is correct for entries you wrote on purpose; it is not correct for compaction debris. `tools/prune_compaction_archive.py` is the retention policy for that one category only: keep the most recent N, drop anything older than a max age, never touch anything else.

Neither `correct_summaries.py` nor `prune_compaction_archive.py` is wired to a cron by default. Point your own scheduler at them once Nachos is actually installed where that cron runs.

Both scripts are plain `argparse` CLIs — run `--help` on either for the full flag list, or see the README's "Recurring memory hygiene" section for the common ones. Dry-run by default; nothing is written or deleted without `--run`.

## Observability

Before trusting any retention default, look at the real numbers: `/nachos-memory-status` reports `compaction-archive` entry count plus the oldest/newest entry's age in days, and the context engine's `get_status()` dict exposes the same two numbers as `nachos_archive_count` / `nachos_archive_oldest_days` for programmatic monitoring. Both read `nachos_core.archive.archive_stats()`, the same function `tools/prune_compaction_archive.py` would act on — so what you see in status is exactly what a prune run would consider.

## Why two plugins, one store

The memory provider and the context engine are registered as separate Hermes entry points (`hermes_agent.memory_providers` and `hermes_agent.plugins`) because Hermes only allows one active provider of each kind — but they read and write the exact same SQLite/flat-file store under `<hermes_home>/nachos/`, keyed by the same `slugify(title)` convention. That's deliberate: compaction-archive entries need to show up in the same manifest and be recallable through the same tool as anything else, not live in a parallel system.
