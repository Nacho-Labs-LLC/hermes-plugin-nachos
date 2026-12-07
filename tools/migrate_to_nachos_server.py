#!/usr/bin/env python3
"""Component 6: migrate a local nachos memory.db into nachos-server.

Read-only on the source — only ever calls list()/get() on the local store,
never put()/remove(). All migrated entries land as 'private' (owner-only);
promoting any of them to 'team'/'common' is a separate, deliberate action
(nachos_memory_promote / nachos-server's /v1/entries/:key/promote), never an
automatic side effect of migration.

Usage:
    migrate_to_nachos_server.py --source ~/.hermes/nachos/memory.db \
        --remote-url http://127.0.0.1:8420 --token <token>              # dry-run
    migrate_to_nachos_server.py --source ... --remote-url ... --token ... --run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nachos_core.store import get_store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Path to the local sqlite memory.db")
    ap.add_argument("--remote-url", required=True, help="nachos-server base URL")
    ap.add_argument("--token", required=True, help="Bearer token for the migrating principal")
    ap.add_argument("--run", action="store_true", help="Actually write (default: dry-run)")
    ap.add_argument("--spot-check", type=int, default=10, help="Entries to byte-for-byte verify after migration")
    ap.add_argument("--request-delay", type=float, default=1.1,
                     help="Seconds between requests, to stay under nachos-server's per-principal rate limit "
                          "(default 1 req/sec refill after an initial burst). Found live: migrating 163 "
                          "entries with no throttling hit 429s after the first 60 (Dec 2026).")
    args = ap.parse_args()

    local = get_store("sqlite", Path(args.source))
    remote = get_store("remote", args.remote_url, token=args.token)

    entries = local.list()
    print(f"Source: {args.source}  entries: {len(entries)}  Mode: {'RUN' if args.run else 'DRY-RUN'}")

    migrated = 0
    failed = 0
    for key, title, summary, category in entries:
        body = local.get(key)
        if body is None:
            print(f"  [{key}] SKIP: no body found in source (shouldn't happen)")
            failed += 1
            continue
        if args.run:
            try:
                remote.put(key, title=title, summary=summary, category=category, body=body)
                migrated += 1
            except Exception as e:  # noqa: BLE001
                print(f"  [{key}] FAILED: {e}")
                failed += 1
            time.sleep(args.request_delay)
        else:
            migrated += 1

    print(f"{'Migrated' if args.run else 'Would migrate'}: {migrated}/{len(entries)}  failed: {failed}")

    if args.run and migrated > 0:
        print(f"\nVerifying: source count == remote count...")
        time.sleep(args.request_delay)
        remote_entries = remote.list()
        if len(remote_entries) < len(entries):
            print(f"  MISMATCH: source had {len(entries)}, remote now has {len(remote_entries)} "
                  f"(remote may have had pre-existing entries from other principals' private data, "
                  f"which this principal correctly cannot see -- compare against what THIS principal sees)")
        else:
            print(f"  remote.list() for this principal shows {len(remote_entries)} entries (>= source count {len(entries)}, ok)")

        print(f"\nSpot-checking {min(args.spot_check, len(entries))} entries byte-for-byte on body...")
        import random
        sample = random.sample(entries, min(args.spot_check, len(entries)))
        mismatches = 0
        for key, *_rest in sample:
            local_body = local.get(key)
            remote_body = remote.get(key)
            time.sleep(args.request_delay)
            if local_body != remote_body:
                print(f"  [{key}] MISMATCH: local and remote bodies differ")
                mismatches += 1
            else:
                print(f"  [{key}] OK ({len(local_body or '')} chars match)")
        print(f"\nSpot-check: {len(sample) - mismatches}/{len(sample)} byte-for-byte matches")
        return 1 if (failed > 0 or mismatches > 0) else 0

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
