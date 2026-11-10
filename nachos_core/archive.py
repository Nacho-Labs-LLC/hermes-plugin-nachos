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
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .store import get_store

logger = logging.getLogger(__name__)

_MAX_BODY_CHARS = 4000
_MAX_MSG_CHARS = 500
_CATEGORY = "compaction-archive"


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
