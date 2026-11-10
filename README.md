# Nachos for Hermes Agent

Nachos is a durable-memory provider and context-compression engine for [Hermes Agent](https://hermes-agent.nousresearch.com). It replaces always-on full-file memory injection with a bounded, two-tier assembly — a table-of-contents manifest plus on-demand recall — and pairs it with a zone-based context-compaction engine that never drops content without a recovery path. See [`docs/architecture.md`](docs/architecture.md) for how and why.

The package is local-first: SQLite and flat-file stores use the standard library, and no LLM call occurs in the request hot path.

## Install

Install Nachos into the same Python environment that runs Hermes:

```bash
python -m pip install "git+https://github.com/Nacho-Labs-LLC/hermes-plugin-nachos.git@v0.6.0"
```

For a reproducible production deployment, pin a full 40-character commit SHA instead of a tag.

Select Nachos for the active Hermes profile:

```bash
hermes config set memory.provider nachos
hermes config set memory.memory_enabled false
```

Start a new session or restart the profile gateway after switching providers. Nachos injects an explicit durable-memory contract that directs the agent to `nachos_memory_recall`, `nachos_memory_put`, and `nachos_memory_remove`.

### Catalog / directory installs

When installing from the Hermes catalog, keep the complete repository root at `$HERMES_HOME/plugins/nachos/` (including `plugin.yaml`, `__init__.py`, `nachos_core/`, and `nachos_hermes/`). Unlike the pip installation above, this single directory exposes both the memory provider and context engine; it does not use the pip-only `nachos-context` entry-point name.

Select `memory.provider: nachos` as above. For Nachos Context, set `context.engine: nachos`; no `hermes plugins enable nachos-context` command is needed for this directory-install path. Start a new session after installation or configuration changes.

## Configuration

Run `hermes memory setup` to configure the packaged provider. Settings are stored at `$HERMES_HOME/nachos/config.json`, so each Hermes profile remains isolated.

| Setting | Default | Meaning |
| --- | --- | --- |
| `store` | `sqlite` | Local durable store: `sqlite` or hand-editable `flatfile`. |
| `manifest_char_budget` | `1200` | Target budget for the always-on manifest. |

Existing `nachos.memory` values in `config.yaml` remain supported for backwards compatibility. Profile-scoped setup values take precedence.

## Tools

- `nachos_memory_recall` — fetch an entry by key or search matching entries.
- `nachos_memory_put` — add or update an entry. Rejects low-signal summaries/bodies (empty, placeholder text, too short).
- `nachos_memory_remove` — delete an entry.
- `/nachos-memory-status` — entry count, store kind, and `compaction-archive` category size + age (oldest/newest, in days) — see "Observability" below.
- `/nachos-memory-list` — render the current manifest.

## Recurring memory hygiene

Two plain `argparse` CLI scripts under `tools/`, both dry-run unless you pass `--run`, neither wired to a live cron — point your own scheduler at them once Nachos is actually installed where that cron runs. Run either with `--help` for the full flag list.

**`tools/correct_summaries.py`** — audits entry summaries against the same quality heuristic `nachos_memory_put` enforces at write time, plus two stricter checks (redundant-with-title, zero-vocabulary-overlap-with-body). Only entries it flags cost an LLM call to rewrite.

```bash
tools/correct_summaries.py                  # dry-run: show what would change
tools/correct_summaries.py --run             # actually rewrite flagged summaries
tools/correct_summaries.py --limit 10        # dry-run, first 10 flagged entries only
tools/correct_summaries.py --store flatfile --path ~/.hermes/nachos/memory.md
```

**`tools/prune_compaction_archive.py`** — retention policy for the `compaction-archive` category only (auto-written by the context engine every time it drops content; not curated memory — never touches anything else). Keeps the most recent `--keep` (default 100), drops anything older than `--max-age-days` (default 14) regardless of count.

```bash
tools/prune_compaction_archive.py                              # dry-run
tools/prune_compaction_archive.py --run                         # actually delete
tools/prune_compaction_archive.py --keep 50 --max-age-days 7 --run   # more aggressive
tools/prune_compaction_archive.py --max-age-days 0 --keep 100 --run  # count-only, no age cutoff
```

Recommended nightly pairing — audit before prune, so a summary isn't swept before it had a chance to be corrected:

```bash
tools/correct_summaries.py --run
tools/prune_compaction_archive.py --run
```

## Observability

Before setting `--keep`/`--max-age-days`, look at real numbers instead of guessing. `/nachos-memory-status` reports the live `compaction-archive` count and age range; the context engine's `get_status()` dict exposes the same two numbers programmatically as `nachos_archive_count` and `nachos_archive_oldest_days`. Both read the exact function (`nachos_core.archive.archive_stats()`) a prune run would act on, so what you see in status is what pruning would consider.

## Nachos Context Engine

A zone-based compaction engine: utilization maps to a zone (green/yellow/orange/red/critical), each picks a graded action, cheaper actions handle most turns without an LLM call. Preserves tool-call/result pairs across any cut. Snapshots and archives dropped content before every destructive action, not just the rare aggressive ones. Details in [`docs/architecture.md`](docs/architecture.md).

Enable it for the active profile, then select it. This replaces Hermes' selected context engine only while `context.engine` is set to `nachos`:

```bash
hermes plugins enable nachos-context
hermes config set context.engine nachos
```

Start a new session after enabling it. Context settings remain under the existing `nachos.compaction` and `nachos.snapshots` configuration sections.

## Privacy and network behavior

Nachos stores its SQLite database, flat-file memory, and snapshots locally under `$HERMES_HOME/nachos/`. Nothing it does makes a network request — the only optional exception is `tools/correct_summaries.py`, which uses Hermes' configured auxiliary LLM client, and only for entries its own heuristic flags.

## Development

```bash
uv sync --group dev
uv run pytest tests -q
uv run ruff check .
.venv/Scripts/python.exe -m pytest tests -q  # Windows
```

The release gate builds a wheel, installs it into a clean environment, loads the `hermes_agent.memory_providers` entry point, and exercises provider registration.

## Experimental policy layer

The YAML policy layer is still experimental. It is not yet a supported installation artifact because it needs profile-safe configuration and packaging before it can be recommended to others.

## License

MIT
