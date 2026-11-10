#!/usr/bin/env python3
"""Companion cron — prune the compaction-archive category.

NOT wired to any live cron by default. nachos_core/archive.py writes one
memory-store entry per destructive compaction action (category
'compaction-archive') so dropped content stays recallable instead of
vanishing (see nachos_hermes/context_engine.py). The memory manifest's
TOC invariant is NEVER drop an entry — correct for curated user memory,
wrong for this one category: it's auto-generated safety-net data nobody
curates, and now that the zone-reachability fix makes prune/light fire
far more often (see context_engine.py's update_model() docstring), it
accumulates fast and would bloat the manifest forever if left alone.

This script is the retention policy for JUST that one category — it
never touches anything else, and it is intentionally pure stdlib: no
LLM, no network, same hot-path-safety posture as the rest of Nachos.

An archive entry is removed if it falls beyond --keep (most recent
survive) OR is older than --max-age-days, whichever is stricter.

Usage:
    prune_compaction_archive.py                  # dry-run (default)
    prune_compaction_archive.py --run             # actually delete
    prune_compaction_archive.py --keep 100 --max-age-days 30
    prune_compaction_archive.py --store flatfile --path ~/.hermes/nachos/memory.md

To schedule (example, nightly), point a Hermes cron at:
    tools/prune_compaction_archive.py --run
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nachos_core.store import get_store  # noqa: E402

_CATEGORY = "compaction-archive"
# Matches the timestamp nachos_core/archive.py embeds in the title:
# "Compaction archive: <session> @ 2026-11-06 12:34:56"
_TS_RE = re.compile(r"@ (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})$")


def _default_path(store_kind: str) -> Path:
    from hermes_constants import get_hermes_home  # type: ignore
    base = Path(get_hermes_home()) / "nachos"
    return base / ("memory.md" if store_kind == "flatfile" else "memory.db")


def parse_timestamp(title: str) -> float:
    """Extract the epoch seconds embedded in the title, or 0.0 if absent.

    0.0 (oldest possible) is the safe default for a title that doesn't
    match the expected shape — such an entry should look ancient and
    get swept rather than silently surviving forever.
    """
    m = _TS_RE.search(title or "")
    if not m:
        return 0.0
    try:
        return time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return 0.0



def select_for_removal(
    entries: List[Tuple[str, str, str, str]],
    *,
    keep: int,
    max_age_days: float,
) -> List[Tuple[str, str, float]]:
    """Return [(key, title, age_days)] for compaction-archive entries to drop.

    Only ever considers entries in the 'compaction-archive' category —
    every other entry (user/curated memory) is untouched regardless of
    --keep/--max-age-days.
    """
    archive = [e for e in entries if e[3] == _CATEGORY]
    dated = [(e[0], e[1], parse_timestamp(e[1])) for e in archive]
    dated.sort(key=lambda t: t[2], reverse=True)  # newest first

    now = time.time()
    to_remove = []
    for idx, (key, title, ts) in enumerate(dated):
        age_days = (now - ts) / 86400 if ts else float("inf")
        beyond_keep = idx >= keep
        too_old = max_age_days > 0 and age_days > max_age_days
        if beyond_keep or too_old:
            to_remove.append((key, title, age_days))
    return to_remove


def main() -> int:
    ap = argparse.ArgumentParser(description="Nachos compaction-archive pruner")
    ap.add_argument("--store", default="sqlite", choices=["sqlite", "flatfile"])
    ap.add_argument("--path", default=None, help="store path (default: ~/.hermes/nachos/...)")
    ap.add_argument("--keep", type=int, default=100,
                     help="most-recent archive entries to always keep (default 100)")
    ap.add_argument("--max-age-days", type=float, default=14.0,
                     help="remove archive entries older than this regardless of "
                          "--keep (default 14; 0 disables the age check)")
    ap.add_argument("--run", action="store_true", help="delete (default: dry-run)")
    args = ap.parse_args()

    path = Path(args.path) if args.path else _default_path(args.store)
    store = get_store(args.store, path)
    entries = store.list()
    archive_count = sum(1 for e in entries if e[3] == _CATEGORY)

    to_remove = select_for_removal(
        entries, keep=args.keep, max_age_days=args.max_age_days,
    )

    print(f"Store: {args.store} @ {path}")
    print(f"Total entries: {len(entries)}   compaction-archive entries: {archive_count}")
    print(f"To remove: {len(to_remove)}   Mode: {'RUN (deletes)' if args.run else 'DRY-RUN'}")
    print("-" * 60)

    for key, title, age_days in to_remove:
        age_str = f"{age_days:.1f}d old" if age_days != float("inf") else "undated"
        print(f"  [{key}] {age_str} — {title}")
        if args.run:
            store.remove(key)

    print("-" * 60)
    print(f"{'Removed' if args.run else 'Would remove'}: {len(to_remove)}/{archive_count} "
          f"compaction-archive entries ({len(entries)} total entries in store)")
    if hasattr(store, "close"):
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
