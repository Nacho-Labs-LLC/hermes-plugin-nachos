"""tools/prune_compaction_archive.py — retention policy for auto-generated
compaction-archive entries, independent of curated memory."""

import sys
import time
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import prune_compaction_archive as pca  # noqa: E402

from nachos_core.store import SqliteStore  # noqa: E402


def _archive_entry(n_days_ago: float, suffix: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S",
                        time.gmtime(time.time() - n_days_ago * 86400))
    title = f"Compaction archive: session-{suffix} @ {ts}"
    return (f"key-{suffix}", title, f"summary {suffix}", "compaction-archive")


class TestParseTimestamp:
    def test_parses_embedded_timestamp(self):
        ts = pca.parse_timestamp("Compaction archive: s1 @ 2026-01-01 00:00:00")
        assert ts > 0

    def test_missing_timestamp_returns_zero(self):
        assert pca.parse_timestamp("Some other title") == 0.0

    def test_malformed_timestamp_returns_zero(self):
        assert pca.parse_timestamp("Compaction archive: s1 @ not-a-date") == 0.0


class TestSelectForRemoval:
    def test_keeps_recent_within_limit(self):
        entries = [_archive_entry(d, str(d)) for d in [1, 2, 3]]
        removed = pca.select_for_removal(entries, keep=10, max_age_days=0)
        assert removed == []

    def test_drops_beyond_keep_count(self):
        entries = [_archive_entry(d, str(d)) for d in range(5)]
        removed = pca.select_for_removal(entries, keep=2, max_age_days=0)
        # 5 entries, keep 2 newest -> 3 removed
        assert len(removed) == 3
        # the newest two (days 0 and 1) must NOT be in the removal list
        removed_keys = {k for k, _t, _a in removed}
        assert "key-0" not in removed_keys
        assert "key-1" not in removed_keys

    def test_drops_older_than_max_age_regardless_of_keep(self):
        entries = [_archive_entry(1, "fresh"), _archive_entry(30, "stale")]
        removed = pca.select_for_removal(entries, keep=100, max_age_days=14)
        removed_keys = {k for k, _t, _a in removed}
        assert "key-stale" in removed_keys
        assert "key-fresh" not in removed_keys

    def test_max_age_zero_disables_age_check(self):
        entries = [_archive_entry(365, "ancient")]
        removed = pca.select_for_removal(entries, keep=100, max_age_days=0)
        assert removed == []

    def test_ignores_non_archive_categories(self):
        entries = [
            _archive_entry(1, "a"),
            ("user-key", "Deposco git workflow", "worktree + SSH", "deposco"),
        ]
        removed = pca.select_for_removal(entries, keep=0, max_age_days=0)
        removed_keys = {k for k, _t, _a in removed}
        assert "key-a" in removed_keys
        assert "user-key" not in removed_keys

    def test_undated_entry_treated_as_oldest(self):
        entries = [
            _archive_entry(1, "dated"),
            ("key-undated", "Compaction archive: no timestamp here",
             "summary", "compaction-archive"),
        ]
        removed = pca.select_for_removal(entries, keep=1, max_age_days=0)
        removed_keys = {k for k, _t, _a in removed}
        assert "key-undated" in removed_keys
        assert "key-dated" not in removed_keys


class TestMainCLI:
    def test_dry_run_reports_without_deleting(self, tmp_path, monkeypatch, capsys):
        db = tmp_path / "mem.db"
        store = SqliteStore(str(db))
        key, title, summary, category = _archive_entry(30, "old")
        store.put(key, title=title, summary=summary, category=category, body="dropped content")
        store.close()

        monkeypatch.setattr(
            sys, "argv",
            ["prune_compaction_archive.py", "--store", "sqlite", "--path", str(db),
             "--keep", "0", "--max-age-days", "14"],
        )
        rc = pca.main()
        out = capsys.readouterr().out
        assert rc == 0
        assert "DRY-RUN" in out
        assert "Would remove: 1/1" in out

        # Dry-run must not have actually deleted anything.
        store2 = SqliteStore(str(db))
        assert store2.get(key) is not None

    def test_run_actually_deletes(self, tmp_path, monkeypatch):
        db = tmp_path / "mem.db"
        store = SqliteStore(str(db))
        key, title, summary, category = _archive_entry(30, "old")
        store.put(key, title=title, summary=summary, category=category, body="dropped content")
        store.close()

        monkeypatch.setattr(
            sys, "argv",
            ["prune_compaction_archive.py", "--store", "sqlite", "--path", str(db),
             "--keep", "0", "--max-age-days", "14", "--run"],
        )
        rc = pca.main()
        assert rc == 0

        store2 = SqliteStore(str(db))
        assert store2.get(key) is None

    def test_curated_memory_never_removed(self, tmp_path, monkeypatch):
        db = tmp_path / "mem.db"
        store = SqliteStore(str(db))
        store.put("user-entry", title="Deposco git workflow",
                  summary="worktree + SSH remote", category="deposco",
                  body="worktree + SSH remote, branches off 3plp.")
        store.close()

        monkeypatch.setattr(
            sys, "argv",
            ["prune_compaction_archive.py", "--store", "sqlite", "--path", str(db),
             "--keep", "0", "--max-age-days", "0", "--run"],
        )
        pca.main()

        store2 = SqliteStore(str(db))
        assert store2.get("user-entry") is not None
