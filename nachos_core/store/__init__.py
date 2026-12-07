"""Nachos memory store seam — 5-method synchronous local interface.

The manifest / recall tiers sit ABOVE this interface and do
not care which driver is underneath. Three drivers ship:

  * SqliteStore (default) — stdlib sqlite3, fast indexed local store.
  * MDStore                — flatfile titled-markdown, hand-editable.
  * RemoteHTTPStore        — talks to nachos-server (company-brain backend).
                             See remote_http_store.py's module docstring: this
                             is a DELIBERATE, BOUNDED exception to the design
                             constraint below (timeout + cache on list/get/
                             search), not a casual one. Read it before
                             changing this driver's behavior.

HARD DESIGN CONSTRAINT (SqliteStore/MDStore): the interface is synchronous
and local. It cannot express a network/async backend by design — this kept
the "list every entry cheaply" manifest requirement always satisfiable.
RemoteHTTPStore is the sanctioned, documented exception for anyone opting
into a shared company-brain backend; it is not a precedent for adding other
network backends without the same safeguards.

Entry shape everywhere: a 4-tuple (key, title, summary, category).
  key      — stable identifier (slug of title for MDStore, PK for sqlite)
  title    — short human label, shown in the manifest
  summary  — one keyword-dense line, shown in the manifest
  category — grouping axis for the manifest (e.g. 'user', 'deposco')
  body     — full content (NOT in the tuple; fetched via get(key))
"""

from __future__ import annotations

from .base import Entry, MemoryStore
from .md_store import MDStore
from .remote_http_store import RemoteHTTPStore
from .sqlite_store import SqliteStore

__all__ = ["Entry", "MDStore", "MemoryStore", "RemoteHTTPStore", "SqliteStore", "get_store"]


def get_store(kind: str, path, *, token: str = ""):
    """Factory: return a store driver by name.

    kind: 'sqlite' (default) | 'flatfile' | 'remote'
    path: filesystem path (sqlite db file / markdown file), OR for 'remote',
          the nachos-server base URL (e.g. https://nachos.internal:8420).
    token: bearer token, required when kind='remote'.
    """
    k = (kind or "sqlite").strip().lower()
    if k in ("sqlite", "sqlite3", "db"):
        return SqliteStore(path)
    if k in ("flatfile", "md", "markdown"):
        return MDStore(path)
    if k in ("remote", "http", "server"):
        return RemoteHTTPStore(str(path), token)
    raise ValueError(
        f"Unknown store kind {kind!r}. Use 'sqlite', 'flatfile', or 'remote'."
    )
