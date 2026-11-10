"""Tests for nachos_core.archive and its wiring into context_engine.compress().

Covers the "lossy by design" fix: prune/slide must (a) snapshot and
(b) archive dropped content into the shared memory store instead of
letting it vanish — and the engine must define summary_target_ratio
itself so Hermes core's duck-typed idle-compaction path never crashes
on it again, regardless of whether the host has its own guard.
"""

import importlib.util
import sys
import types
from pathlib import Path

from nachos_core.archive import archive_dropped_messages, archive_stats, digest_messages
from nachos_core.snapshots import SnapshotStore
from nachos_core.store import get_store


def _msg(role, content="", **extra):
    m = {"role": role, "content": content}
    m.update(extra)
    return m


class TestDigestMessages:
    def test_renders_role_and_text(self):
        out = digest_messages([_msg("user", "hello there"),
                                _msg("assistant", "hi back")])
        assert "[user] hello there" in out
        assert "[assistant] hi back" in out

    def test_skips_empty_content(self):
        out = digest_messages([_msg("tool", ""), _msg("user", "real")])
        assert "[user] real" in out
        assert out.count("[") == 1

    def test_empty_list_returns_empty(self):
        assert digest_messages([]) == ""


class TestArchiveDroppedMessages:
    def test_writes_recallable_entry(self, tmp_path):
        key = archive_dropped_messages(
            tmp_path, "session-1",
            [_msg("tool", "some pruned tool output" * 5)],
            action="prune",
        )
        assert key is not None
        store = get_store("sqlite", tmp_path / "nachos" / "memory.db")
        body = store.get(key)
        assert body is not None
        assert "pruned tool output" in body

    def test_no_dropped_messages_is_noop(self, tmp_path):
        assert archive_dropped_messages(tmp_path, "s1", []) is None

    def test_never_raises_on_bad_hermes_home(self):
        # A path that can't be created (e.g. permission-ish weirdness) must
        # degrade to None, not propagate — compaction can't depend on this.
        bad_path = Path("/nonexistent-root-xyz/does/not/exist")
        assert archive_dropped_messages(
            bad_path, "s1", [_msg("user", "x")],
        ) is None


# ---------------------------------------------------------------------------
# Full engine wiring: prune/slide must snapshot AND archive
# ---------------------------------------------------------------------------

ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "nachos_hermes"
    / "context_engine.py"
)


def _load_engine(monkeypatch):
    agent_module = types.ModuleType("agent")
    context_engine_module = types.ModuleType("agent.context_engine")

    class ContextEngine:
        def get_status(self):
            return {}

    context_engine_module.ContextEngine = ContextEngine
    agent_module.context_engine = context_engine_module
    monkeypatch.setitem(sys.modules, "agent", agent_module)
    monkeypatch.setitem(sys.modules, "agent.context_engine", context_engine_module)

    spec = importlib.util.spec_from_file_location(
        "nachos_context_engine_archive_test", ENGINE_PATH,
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestArchiveStats:
    def test_empty_store_returns_zero(self, tmp_path):
        stats = archive_stats(tmp_path)
        assert stats == {"count": 0, "oldest_days": None, "newest_days": None}

    def test_counts_only_compaction_archive_category(self, tmp_path):
        archive_dropped_messages(tmp_path, "s1", [_msg("tool", "dropped content here")])
        store = get_store("sqlite", tmp_path / "nachos" / "memory.db")
        store.put("curated", title="Curated entry", summary="not archive",
                  category="deposco", body="not archive, don't count me")
        stats = archive_stats(tmp_path)
        assert stats["count"] == 1

    def test_oldest_and_newest_reported_in_days(self, tmp_path):
        import time as _time

        store = get_store("sqlite", tmp_path / "nachos" / "memory.db")
        new_ts = _time.strftime("%Y-%m-%d %H:%M:%S", _time.gmtime())
        old_ts = _time.strftime(
            "%Y-%m-%d %H:%M:%S", _time.gmtime(_time.time() - 10 * 86400),
        )
        store.put("k1", title=f"Compaction archive: s1 @ {new_ts}",
                  summary="recent", category="compaction-archive", body="x content here")
        store.put("k2", title=f"Compaction archive: s2 @ {old_ts}",
                  summary="stale", category="compaction-archive", body="y content here")
        stats = archive_stats(tmp_path)
        assert stats["count"] == 2
        assert stats["newest_days"] < 1
        assert 9 < stats["oldest_days"] < 11

    def test_never_raises_on_bad_hermes_home(self):
        stats = archive_stats(Path("/nonexistent-root-xyz/does/not/exist"))
        assert stats == {"count": 0, "oldest_days": None, "newest_days": None}


class TestEngineSummaryTargetRatioGuard:
    def test_engine_defines_summary_target_ratio_itself(self, monkeypatch):
        """Regression test for the recurring AttributeError crash: Hermes
        core's idle-compaction path reads `_compressor.summary_target_ratio`
        unguarded against ANY ContextEngine, including plugin engines that
        don't implement it per the ABC. Fixing it here means it no longer
        matters whether the host has (or keeps) its own guard."""
        module = _load_engine(monkeypatch)
        engine = module.NachosContextEngine()
        assert isinstance(getattr(engine, "summary_target_ratio", None),
                          (int, float))


class TestEngineArchivesDroppedContent:
    def test_prune_zone_is_reachable_end_to_end(self, tmp_path, monkeypatch):
        """Regression test: update_model() used to derive threshold_tokens
        from light_compaction (0.75), which made should_compress()'s own
        gate unreachable below 75% — the cheap prune zone (0.60-0.75)
        could never fire through the normal compress() path. Confirms it
        does now."""
        module = _load_engine(monkeypatch)
        engine = module.NachosContextEngine()
        engine.on_session_start("session-prune-1", hermes_home=str(tmp_path))
        engine.update_model("test-main", 200_000)

        messages = [_msg("user", "1")] + [
            _msg("tool", f"old result {i} " * 50, tool_call_id=f"t{i}")
            for i in range(10)
        ]
        # 125k/200k = 0.625 -> yellow/prune zone (0.60-0.75).
        assert engine.should_compress(125_000)
        out = engine.compress(messages, current_tokens=125_000)
        assert engine._last_decision.zone == "yellow"
        assert engine._last_decision.action == "prune"
        assert len(out) == len(messages)  # prune blanks content, keeps shape

        # Prune is a destructive action — must snapshot too (no exceptions).
        snaps = SnapshotStore(tmp_path / "nachos" / "snapshots", "session-prune-1").list()
        assert len(snaps) >= 1

    def test_light_action_archives_and_snapshots(self, tmp_path, monkeypatch):
        module = _load_engine(monkeypatch)
        engine = module.NachosContextEngine()
        engine.on_session_start("session-arch-1", hermes_home=str(tmp_path))
        engine.update_model("test-main", 200_000)

        messages = (
            [_msg("system", "sys"), _msg("user", "first")]
            + [_msg("user", f"middle filler {i} " * 50) for i in range(10)]
            + [_msg("assistant", "tail 1"), _msg("user", "tail 2")]
        )
        # 160k/200k = 0.80 -> orange/light zone (between 0.75 and 0.85).
        out = engine.compress(messages, current_tokens=160_000)
        assert len(out) <= len(messages)

        # Snapshot happened (every destructive action snapshots, not just
        # the rare aggressive/emergency ones).
        snaps = SnapshotStore(tmp_path / "nachos" / "snapshots", "session-arch-1").list()
        assert len(snaps) >= 1

        # Dropped tool content was archived into the shared memory store,
        # not just discarded.
        store = get_store("sqlite", tmp_path / "nachos" / "memory.db")
        entries = store.list()
        archive_entries = [e for e in entries if e[3] == "compaction-archive"]
        assert len(archive_entries) >= 1

        status = engine.get_status()
        assert status["nachos_archive_count"] >= 1
        assert status["nachos_archive_oldest_days"] is not None
