"""RemoteHTTPStore — client driver for nachos-server (the company-brain backend).

**Deliberately bends a documented design rule — read this before touching this file.**

``nachos_core/store/__init__.py``'s module docstring states a hard design
constraint: the MemoryStore interface is "synchronous and local" and "cannot
express a network/async backend by design," because ``list()`` backs
``system_prompt_block()``, which runs on EVERY turn (see memory_provider.py)
and "must be cheap."

This driver exists anyway, for Nate's company-brain build
(~/.hermes/plans/2026-12-07_153300-nachos-v1-company-brain.md, Component 4).
The violation is real, not a technicality — every list()/get()/search() call
now depends on a network round-trip that did not exist before. It is bounded,
not eliminated:

  * A short, hard timeout on every call (default 2s connect / 3s read) so a
    slow or down server degrades a turn's latency, it does not hang it.
  * ``list()`` additionally caches for ``list_cache_ttl`` seconds (default 30)
    and falls back to the LAST GOOD cache (not empty) on a fresh failure, so
    a transient outage doesn't blank the manifest for everyone mid-incident.
  * ``list()``/``get()``/``search()`` NEVER raise on a network failure — they
    degrade to "nothing found," matching ``system_prompt_block()``'s existing
    ``except Exception`` guard and keeping ``_recall()`` (which does NOT wrap
    ``get()``/``search()`` in its own try/except) from crashing a tool call
    on a transient blip.
  * ``put()``/``remove()``/``promote()`` DO raise on failure — these are
    explicit, caller-initiated writes where silent failure would be worse
    than a visible error. ``memory_provider.py``'s ``_put()``/``_remove()``
    already wrap store calls in try/except and surface a JSON error, so this
    is consistent with the existing contract for those two methods.

If this tradeoff ever stops being acceptable (e.g. nachos-server's latency or
uptime becomes a real problem), the fix is a shorter cache TTL or a
background refresh thread for list() — not silently reverting to local-only,
which would strand anyone who adopted the company brain.

Zero non-stdlib dependencies, matching SqliteStore's "zero external deps"
convention — plain urllib, not requests/httpx.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import List, Optional
from urllib.parse import quote, urlencode

from .base import Entry, MemoryStore

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_SECONDS = 2.0
_READ_TIMEOUT_SECONDS = 3.0
_DEFAULT_LIST_CACHE_TTL_SECONDS = 30.0


class RemoteHTTPStore(MemoryStore):
    """Talks to nachos-server's HTTP API. See module docstring for the
    documented, bounded violation of the "local only" store-interface rule.
    """

    def __init__(self, base_url: str, token: str, *, list_cache_ttl: float = _DEFAULT_LIST_CACHE_TTL_SECONDS):
        if not base_url:
            raise ValueError("RemoteHTTPStore requires a base_url (nachos.memory.remote_url)")
        if not token:
            raise ValueError("RemoteHTTPStore requires a token (nachos.memory.remote_token)")
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._list_cache_ttl = max(0.0, list_cache_ttl)
        self._list_cache: Optional[List[Entry]] = None
        self._list_cache_at: float = 0.0

    # -- transport -----------------------------------------------------

    def _request(self, method: str, path: str, *, body: Optional[dict] = None) -> dict:
        url = f"{self._base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self._token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=_CONNECT_TIMEOUT_SECONDS + _READ_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    # -- MemoryStore interface ------------------------------------------

    def list(self) -> List[Entry]:
        """Cached, degrades to the last good cache (or []) on failure. Never raises
        — see module docstring for why. Manifest rendering tolerates an empty
        list already (memory_provider.system_prompt_block checks `if not entries`)."""
        now = time.monotonic()
        if self._list_cache is not None and (now - self._list_cache_at) < self._list_cache_ttl:
            return self._list_cache
        try:
            payload = self._request("GET", "/v1/entries")
            entries: List[Entry] = [
                (e["key"], e["title"], e["summary"], e["category"]) for e in payload.get("entries", [])
            ]
            self._list_cache = entries
            self._list_cache_at = now
            return entries
        except Exception as e:  # noqa: BLE001 — see module docstring: degrade, never raise
            logger.warning("RemoteHTTPStore.list() failed (%s); using %s", e,
                            "last good cache" if self._list_cache is not None else "empty list")
            return self._list_cache if self._list_cache is not None else []

    def get(self, key: str) -> Optional[str]:
        try:
            payload = self._request("GET", f"/v1/entries/{quote(key, safe='')}")
            return payload.get("entry", {}).get("body")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            logger.warning("RemoteHTTPStore.get(%r) failed: %s", key, e)
            return None
        except Exception as e:  # noqa: BLE001 — degrade, never raise (see module docstring)
            logger.warning("RemoteHTTPStore.get(%r) failed: %s", key, e)
            return None

    def search(self, query: str) -> List[str]:
        q = (query or "").strip()
        if not q:
            return []
        try:
            payload = self._request("GET", f"/v1/search?{urlencode({'q': q})}")
            return [r["key"] for r in payload.get("results", [])]
        except Exception as e:  # noqa: BLE001 — degrade, never raise (see module docstring)
            logger.warning("RemoteHTTPStore.search(%r) failed: %s", query, e)
            return []

    def put(self, key: str, *, title: str, summary: str, category: str, body: str) -> None:
        """Raises on failure — an explicit write silently no-opping would be
        worse than a visible error. Caller (_put in memory_provider.py)
        already wraps this in try/except and surfaces a JSON error."""
        self._request(
            "POST",
            "/v1/entries",
            body={"key": key, "title": title, "summary": summary, "category": category, "body": body},
        )
        self._list_cache = None  # invalidate so the next manifest render sees this write

    def remove(self, key: str) -> None:
        """Raises on failure — see put()'s docstring for why."""
        try:
            self._request("DELETE", f"/v1/entries/{quote(key, safe='')}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        self._list_cache = None

    # -- extension beyond the base ABC: visibility promotion ------------
    # Not part of MemoryStore (a local sqlite/flatfile store has no concept
    # of visibility tiers), but needed for the company-brain use case.
    # Exposed as a plain method; wiring a nachos_memory_promote tool is a
    # separate, later piece (not required for Components 1-4 to be useful).

    def promote(self, key: str, visibility: str) -> None:
        self._request("POST", f"/v1/entries/{quote(key, safe='')}/promote", body={"visibility": visibility})
