"""Compaction archive — persist dropped content into the shared memory store.

When the context engine prunes or slides content out of the live
context, it used to just discard it. This writes a compact digest into
the SAME local store the nachos memory plugin uses (sqlite/flatfile,
same path convention: <hermes_home>/nachos/memory.{db,md}), under the
'compaction-archive' category — so it stays queryable via
nachos_memory_recall / visible in the manifest, instead of vanishing.

This is best-effort and never raises: archival failing must never break
compaction itself. Pure stdlib, no LLM.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .store import get_store

logger = logging.getLogger(__name__)

_MAX_BODY_CHARS = 4000
_MAX_MSG_CHARS = 500
_CATEGORY = "compaction-archive"
# Matches the timestamp this module embeds in the title:
# "Compaction archive: <session> @ 2026-11-06 12:34:56"
_TS_RE = re.compile(r"@ (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})$")


def parse_archive_timestamp(title: str) -> float:
    """Extract the epoch seconds embedded in an archive title, or 0.0.

    0.0 (oldest possible) is the safe default for a title that doesn't
    match the expected shape — such an entry should look ancient and
    get swept/flagged rather than silently surviving forever. Shared by
    archive_stats() here and tools/prune_compaction_archive.py so both
    agree on what "age" means for the exact same title format.
    """
    m = _TS_RE.search(title or "")
    if not m:
        return 0.0
    try:
        return time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return 0.0


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for blk in content:
            if isinstance(blk, dict):
                t = blk.get("text") or blk.get("content")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def digest_messages(messages: List[Dict[str, Any]]) -> str:
    """Render dropped messages into one compact, readable body."""
    lines = []
    for m in messages:
        role = m.get("role", "?")
        text = _content_text(m.get("content")).strip()
        if not text:
            continue
        lines.append(f"[{role}] {text[:_MAX_MSG_CHARS]}")
    return "\n".join(lines)[:_MAX_BODY_CHARS]


def resolve_store_path(hermes_home: Path, store_kind: str) -> Path:
    mem_dir = Path(hermes_home) / "nachos"
    mem_dir.mkdir(parents=True, exist_ok=True)
    return mem_dir / ("memory.md" if store_kind == "flatfile" else "memory.db")


def archive_dropped_messages(
    hermes_home: Path,
    session_id: str,
    dropped_messages: List[Dict[str, Any]],
    *,
    store_kind: str = "sqlite",
    action: str = "compaction",
) -> Optional[str]:
    """Persist dropped messages as a recallable memory entry.

    Returns the stored key, or None if there was nothing worth archiving
    or archival failed (best-effort — never raises).
    """
    if not dropped_messages:
        return None
    try:
        body = digest_messages(dropped_messages)
        if not body:
            return None
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        title = f"Compaction archive: {session_id or 'unknown-session'} @ {ts}"
        summary = (
            f"{len(dropped_messages)} messages dropped by {action} "
            f"compaction at {ts} (session {session_id or 'unknown'})"
        )
        from .store.md_store import slugify

        key = slugify(title)
        path = resolve_store_path(Path(hermes_home), store_kind)
        store = get_store(store_kind, path)
        try:
            store.put(key, title=title, summary=summary,
                      category=_CATEGORY, body=body)
        finally:
            if hasattr(store, "close"):
                store.close()
        return key
    except Exception as e:
        logger.debug("Nachos compaction archive failed: %s", e)
        return None


def archive_stats(hermes_home: Path, store_kind: str = "sqlite") -> Dict[str, Any]:
    """Count + age range of compaction-archive entries. Never raises.

    Observability for the hygiene loop: lets a status command answer
    "how many archive entries exist and how old is the oldest one" so
    retention defaults (tools/prune_compaction_archive.py's --keep /
    --max-age-days) can be tuned from real numbers instead of guesses.
    """
    try:
        path = resolve_store_path(Path(hermes_home), store_kind)
        store = get_store(store_kind, path)
        try:
            entries = store.list()
        finally:
            if hasattr(store, "close"):
                store.close()
    except Exception as e:
        logger.debug("Nachos archive_stats failed: %s", e)
        return {"count": 0, "oldest_days": None, "newest_days": None}

    archive = [e for e in entries if e[3] == _CATEGORY]
    if not archive:
        return {"count": 0, "oldest_days": None, "newest_days": None}

    now = time.time()
    ages = []
    for (_key, title, _summary, _category) in archive:
        ts = parse_archive_timestamp(title)
        ages.append((now - ts) / 86400 if ts else float("inf"))
    finite_ages = [a for a in ages if a != float("inf")]
    return {
        "count": len(archive),
        "oldest_days": round(max(finite_ages), 1) if finite_ages else None,
        "newest_days": round(min(finite_ages), 1) if finite_ages else None,
    }
