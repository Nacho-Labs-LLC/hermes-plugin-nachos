"""Nachos memory provider — 2-tier manifest assembly.

Replaces always-on full memory injection (which has a hard char ceiling)
with a bounded, scalable assembly:

  TIER 1  MANIFEST  — system_prompt_block(): a never-truncating table of
                      contents (title — summary, grouped by category).
                      Scales with entry COUNT, not entry body size. This
                      is the ONLY thing injected unprompted, every turn.
  TIER 2  RECALL    — nachos_memory_recall tool: pull any entry on demand,
                      by key or by query. The agent decides when memory
                      is relevant from the manifest's title/summary and
                      asks for it explicitly.

A prior design had a third, speculative "prefetch" tier that auto-injected
ranked entry bodies every turn without being asked. It was removed: the
ranking only scored title+summary text (not body), so it was a cheap
heuristic guessing relevance blind, it cost a fixed context budget on
every single turn regardless of whether the turn needed memory at all,
and in practice it had no reliable way to prove it was ever used. The
fix for "the agent doesn't always recognize when to recall" is writing
better summaries (see nachos_memory_put's write-time quality gate below,
and tools/correct_summaries.py for a periodic audit pass), not injecting
unasked-for content speculatively.

Storage is a local seam (SQLite default / flatfile option). No LLM in
the hot path ever.

Config (all under nachos.memory, all optional):
    nachos:
      memory:
        store: sqlite            # sqlite | flatfile
        manifest_char_budget: 1200

Activate with:  memory.provider: nachos
And disable built-in full injection:  memory.memory_enabled: false

Slash commands:
  /nachos-memory-status  — entry count, store kind
  /nachos-memory-list    — render the manifest
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from agent.memory_provider import MemoryProvider  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - exercised outside Hermes
    class MemoryProvider:  # type: ignore[no-redef]
        """Fallback base so the module stays importable outside Hermes."""

        pass

from nachos_core.archive import archive_stats  # noqa: E402
from nachos_core.quality import low_signal_reason  # noqa: E402
from nachos_core.snapshots import SnapshotStore  # noqa: E402
from nachos_core.store import get_store  # noqa: E402
from nachos_core.store.md_store import slugify  # noqa: E402
from nachos_core.toc import render_toc  # noqa: E402

logger = logging.getLogger(__name__)

_DEFAULTS = {
    "store": "sqlite",
    "manifest_char_budget": 1200,
    "remote_url": "",
    "remote_token": "",
}


class NachosMemoryProvider(MemoryProvider):
    """2-tier manifest memory provider (manifest / recall)."""

    pre_compress_checkpoint_api_version = 2

    def __init__(self):
        self._store = None
        self._cfg = dict(_DEFAULTS)
        self._session_id = ""
        self._primary = True
        self._checkpoint_root: Optional[Path] = None
        self._checkpoint_digests: Dict[str, str] = {}
        self._hermes_home: Optional[Path] = None

    @property
    def name(self) -> str:
        return "nachos"

    def is_available(self) -> bool:
        return True  # local, always ready

    # -- lifecycle ---------------------------------------------------------

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id or ""
        self._primary = (kwargs.get("agent_context", "primary") == "primary")
        configured_home = kwargs.get("hermes_home")
        if configured_home:
            hermes_home = Path(configured_home)
        else:
            from hermes_constants import get_hermes_home  # type: ignore

            hermes_home = Path(get_hermes_home())
        self._load_config(hermes_home)
        mem_dir = hermes_home / "nachos"
        mem_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoint_root = mem_dir / "snapshots"
        self._hermes_home = hermes_home

        store_kind = self._cfg["store"]
        mem_path: Any
        extra_kwargs: Dict[str, Any] = {}
        if store_kind == "remote":
            mem_path = self._cfg["remote_url"]
            extra_kwargs = {"token": self._cfg["remote_token"]}
        else:
            mem_path = mem_dir / ("memory.md" if store_kind == "flatfile" else "memory.db")

        try:
            self._store = get_store(store_kind, mem_path, **extra_kwargs)
        except Exception as e:
            logger.error("Nachos memory store init failed (%s); disabling.", e)
            self._store = None

        logger.info(
            "Nachos memory provider initialized (session=%s, store=%s, "
            "primary=%s)",
            self._session_id, store_kind, self._primary,
        )

    def _apply_config(self, values: Dict[str, Any]) -> None:
        for key, default in _DEFAULTS.items():
            value = values.get(key)
            if isinstance(default, int) and isinstance(value, (int, float)):
                self._cfg[key] = int(value)
            elif isinstance(default, str) and isinstance(value, str) and value.strip():
                self._cfg[key] = value.strip()

    def _load_config(self, hermes_home: Path) -> None:
        """Load legacy config.yaml settings, then profile-scoped setup values."""
        try:
            from hermes_cli.config import cfg_get, load_config

            cfg = load_config()
            self._apply_config({
                key: cfg_get(cfg, "nachos", "memory", key)
                for key in _DEFAULTS
            })
        except Exception as e:
            logger.debug("Nachos memory config load failed: %s", e)

        config_path = hermes_home / "nachos" / "config.json"
        try:
            values = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(values, dict):
                self._apply_config(values)
        except FileNotFoundError:
            pass
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Nachos setup config load failed: %s", e)

    def get_config_schema(self) -> List[Dict[str, Any]]:
        """Expose the local storage settings to Hermes setup UIs."""
        return [
            {"key": "store", "description": "Durable memory store format.",
             "default": _DEFAULTS["store"], "choices": ["sqlite", "flatfile", "remote"]},
            {"key": "manifest_char_budget", "description": "Maximum characters used by the durable-memory manifest.",
             "default": _DEFAULTS["manifest_char_budget"], "type": "int"},
            {"key": "remote_url", "description": "nachos-server base URL. Required when store='remote'.",
             "default": _DEFAULTS["remote_url"], "type": "str"},
            {"key": "remote_token", "description": "Bearer token for nachos-server. Required when store='remote'. "
             "Issued via nachos-server's admin CLI, never shared/checked into config files meant for version control.",
             "default": _DEFAULTS["remote_token"], "type": "str", "secret": True},
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        """Persist setup values under the active profile without touching config.yaml."""
        selected = {key: values[key] for key in _DEFAULTS if key in values}
        self._apply_config(selected)

        config_path = Path(hermes_home) / "nachos" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = config_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(self._cfg, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(config_path)

    # -- TIER 1: manifest --------------------------------------------------

    def system_prompt_block(self) -> str:
        contract = (
            "# Active durable-memory backend\n"
            "Nachos is the active, authoritative durable-memory provider for this "
            "profile. Use `nachos_memory_recall`, `nachos_memory_put`, and "
            "`nachos_memory_remove` for durable memory. Do not use Hermes built-in "
            "memory for durable writes; it must remain disabled "
            "(`memory.memory_enabled: false`)."
        )
        if not self._store:
            return contract
        try:
            entries = self._store.list()
        except Exception as e:
            logger.debug("Nachos manifest list failed: %s", e)
            return contract
        if not entries:
            return contract
        manifest = render_toc(
            entries,
            char_budget=self._cfg["manifest_char_budget"],
        )
        return f"{contract}\n\n{manifest}" if manifest else contract

    # -- TIER 2: recall + curation tools ------------------------------------

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        """Checkpoint the transcript before a fail-closed compression pass."""
        if not self._session_id:
            raise RuntimeError("Nachos checkpoint requires a session id")
        root = getattr(self, "_checkpoint_root", None)
        if root is None:
            raise RuntimeError("Nachos checkpoint store is not initialized")
        digest = hashlib.sha256(
            json.dumps(messages, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        previous = self._checkpoint_digests.get(self._session_id)
        if previous == digest:
            return f"checkpoint: {digest[:12]}"
        SnapshotStore(root, self._session_id).save(
            messages=list(messages), reason="pre-compress-checkpoint",
            notes=[f"sha256={digest}"],
        )
        self._checkpoint_digests[self._session_id] = digest
        return f"checkpoint: {digest[:12]}"

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [RECALL_SCHEMA, PUT_SCHEMA, REMOVE_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if not self._store:
            return json.dumps({"error": "Nachos memory store not available"})
        if tool_name == "nachos_memory_recall":
            return self._recall(args)
        if tool_name == "nachos_memory_put":
            return self._put(args)
        if tool_name == "nachos_memory_remove":
            return self._remove(args)
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    def _recall(self, args: Dict[str, Any]) -> str:
        key = (args.get("key") or "").strip()
        query = (args.get("query") or "").strip()
        if key:
            body = self._store.get(key)
            if body is None:
                return json.dumps({"error": f"No entry with key {key!r}"})
            return json.dumps({"key": key, "body": body})
        if query:
            keys = self._store.search(query)
            results = [{"key": k, "body": self._store.get(k)} for k in keys[:10]]
            return json.dumps({"query": query, "count": len(results),
                               "results": results})
        return json.dumps({"error": "Provide 'key' or 'query'."})

    def _put(self, args: Dict[str, Any]) -> str:
        if not self._primary:
            return json.dumps({"skipped": "non-primary agent context"})
        title = (args.get("title") or "").strip()
        if not title:
            return json.dumps({"error": "title is required"})
        body = (args.get("body") or "").strip()
        body_reason = low_signal_reason(body)
        if body_reason:
            return json.dumps({
                "error": f"body is low-signal ({body_reason}); write real "
                         "content, not a placeholder.",
            })
        # self-correcting summary (v1: no LLM): caller summary, else derive
        # from the first non-blank line of the body.
        summary = (args.get("summary") or "").strip()
        if not summary:
            summary = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
        summary_reason = low_signal_reason(summary)
        if summary_reason:
            return json.dumps({
                "error": f"summary is low-signal ({summary_reason}); this is "
                         "the ONLY text the agent sees in the manifest for "
                         "this entry without recalling it — write a real, "
                         "keyword-dense summary.",
            })
        category = (args.get("category") or "general").strip()
        key = slugify(title)
        try:
            self._store.put(key, title=title, summary=summary,
                            category=category, body=body)
        except Exception as e:
            return json.dumps({"error": str(e)})
        return json.dumps({"stored": key, "title": title, "category": category})

    def _remove(self, args: Dict[str, Any]) -> str:
        if not self._primary:
            return json.dumps({"skipped": "non-primary agent context"})
        key = (args.get("key") or "").strip()
        if not key and args.get("title"):
            key = slugify(args["title"].strip())
        if not key:
            return json.dumps({"error": "Provide 'key' or 'title'."})
        try:
            self._store.remove(key)
        except Exception as e:
            return json.dumps({"error": str(e)})
        return json.dumps({"removed": key})

    # -- mirror built-in memory writes -------------------------------------

    def on_memory_write(self, action: str, target: str, content: str,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
        """Best-effort mirror of built-in memory writes into the store.

        Lets nothing be lost if built-in injection is later disabled.
        Never raises.
        """
        if not self._store or not self._primary:
            return
        try:
            meta = metadata or {}
            content = (content or "").strip()

            if action == "remove":
                # On remove the core passes content="" and puts the entry's
                # identifying text in metadata["old_text"] (see memory_manager
                # notify_memory_tool_write). The caller does NOT know nachos's
                # key, and old_text is often a substring, not the full body.
                # A naive slug-of-content remove() silently no-ops for any
                # entry not written by this hook (e.g. seeded via
                # nachos_memory_put), leaving a zombie that is recalled forever
                # despite being "deleted". Resolve the real key by matching
                # old_text against stored bodies.
                old_text = str(meta.get("old_text") or content or "").strip()
                if not old_text:
                    return
                target_key = None
                # exact slug of the first line (fast path for hook-written entries)
                first_ot = next((ln.strip() for ln in old_text.splitlines() if ln.strip()), "")
                slug_key = slugify(first_ot[:60])
                if self._store.get(slug_key) is not None:
                    target_key = slug_key
                else:
                    # old_text may be a substring OR a superset of the stored
                    # body (the built-in tool's match text and the stored body
                    # can diverge in the tail). Anchor on a short stable prefix
                    # of the first line — memory entries are stored body-first,
                    # so the opening chars are the reliable discriminator.
                    anchor = first_ot[:40]
                    for cand in self._store.search(anchor):
                        body = (self._store.get(cand) or "").strip()
                        if anchor and (anchor in body or body[:40] == anchor):
                            target_key = cand
                            break
                if target_key is not None:
                    self._store.remove(target_key)
                else:
                    logger.debug("Nachos remove: no store entry matches %r", old_text[:40])
                return

            if not content:
                return
            first = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
            title = first[:60] if first else "untitled"
            key = slugify(title)
            # Converge with the nachos-native write path (nachos_memory_put):
            # use the target ("memory"/"user") directly as the category rather
            # than a "builtin-" prefix, so both writers land in the same
            # manifest groups and share the slug-of-first-line key convention.
            # A "builtin-" prefix here forks the store into parallel category
            # trees that never merge, reaccumulating dupes over time.
            category = target or "memory"
            self._store.put(key, title=title, summary=first,
                            category=category, body=content)
        except Exception as e:
            logger.debug("Nachos on_memory_write mirror failed: %s", e)

    def shutdown(self) -> None:
        try:
            if self._store and hasattr(self._store, "close"):
                self._store.close()
        except Exception:
            pass

    # -- helpers for slash commands ----------------------------------------

    def _entry_count(self) -> int:
        try:
            return len(self._store.list()) if self._store else 0
        except Exception:
            return 0

    def _archive_stats(self) -> Dict[str, Any]:
        if not self._hermes_home:
            return {"count": 0, "oldest_days": None, "newest_days": None}
        return archive_stats(self._hermes_home, self._cfg["store"])


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

RECALL_SCHEMA = {
    "name": "nachos_memory_recall",
    "description": (
        "Pull full memory entry content on demand. Provide 'key' for an "
        "exact entry (from the manifest), or 'query' to search bodies and "
        "return matching entries. Use when the manifest shows an entry "
        "exists and you need its full text."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "key": {"type": "string", "description": "Exact entry key (slug of title)."},
            "query": {"type": "string", "description": "Substring search over entries."},
        },
    },
}

PUT_SCHEMA = {
    "name": "nachos_memory_put",
    "description": (
        "Add or update a memory entry. key is derived from the title "
        "(slug). If summary is omitted it's taken from the first line of "
        "body — write body summary-first. category groups the entry in the "
        "manifest. Both body and summary are rejected if low-signal (empty, "
        "a placeholder like 'TODO'/'nothing', too short, or a single "
        "repeated word) — write real, keyword-dense content."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Short label (becomes the key)."},
            "summary": {"type": "string", "description": "One keyword-dense line for the manifest. Optional; derived from body[0] if absent."},
            "category": {"type": "string", "description": "Manifest group (e.g. 'deposco', 'user'). Default 'general'."},
            "body": {"type": "string", "description": "Full entry content."},
        },
        "required": ["title", "body"],
    },
}

REMOVE_SCHEMA = {
    "name": "nachos_memory_remove",
    "description": "Delete a memory entry by 'key' or 'title'.",
    "parameters": {
        "type": "object",
        "properties": {
            "key": {"type": "string", "description": "Entry key."},
            "title": {"type": "string", "description": "Entry title (slugified to key)."},
        },
    },
}


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------

def _make_status_handler(provider: NachosMemoryProvider):
    def _status(_raw_args: str) -> str:
        stats = provider._archive_stats()
        lines = [
            "Nachos memory (2-tier manifest)",
            f"  store          : {provider._cfg['store']}",
            f"  entries        : {provider._entry_count()}",
            f"  compaction-archive entries : {stats['count']}"
            + (f" (oldest {stats['oldest_days']}d, newest {stats['newest_days']}d)"
               if stats["count"] else ""),
            f"  session        : {provider._session_id or '-'}",
        ]
        return "\n".join(lines)
    return _status


def _make_list_handler(provider: NachosMemoryProvider):
    def _list(_raw_args: str) -> str:
        block = provider.system_prompt_block()
        return block or "Nachos memory is empty."
    return _list


# ---------------------------------------------------------------------------
# Plugin entry point
# ---------------------------------------------------------------------------

def register(ctx) -> None:
    provider = NachosMemoryProvider()
    ctx.register_memory_provider(provider)

    ctx.register_command(
        "nachos-memory-status",
        _make_status_handler(provider),
        "Nachos memory status — store kind, entry count, compaction-archive age/count",
    )
    ctx.register_command(
        "nachos-memory-list",
        _make_list_handler(provider),
        "Render the Nachos memory manifest (table of contents)",
    )
