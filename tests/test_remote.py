"""Remote transport fail-closed contracts; real PG/model/HTTP matrix is server tests/stage2.test.ts."""

import json

import pytest

from nachos_hermes.memory_provider import NachosMemoryProvider
from nachos_hermes.remote import RemoteClient, RemoteError, profile_token, tool_call


def test_profile_secret_never_uses_process_or_other_home(tmp_path, monkeypatch):
    monkeypatch.setenv("FIXTURE_TOKEN", "global-secret-must-not-be-used")
    with pytest.raises(RemoteError, match="profile_secret_unavailable"):
        profile_token(tmp_path, "FIXTURE_TOKEN")
    (tmp_path / ".env").write_text("FIXTURE_TOKEN=synthetic-home-a-token\n")
    assert profile_token(tmp_path, "FIXTURE_TOKEN") == "synthetic-home-a-token"
    (tmp_path / ".env").write_text(
        "FIXTURE_TOKEN=synthetic-home-a-token\nFIXTURE_TOKEN=synthetic-home-b-token\n"
    )
    with pytest.raises(RemoteError, match="profile_secret_unavailable"):
        profile_token(tmp_path, "FIXTURE_TOKEN")
    (tmp_path / ".env").unlink()
    other = tmp_path / "elsewhere"
    other.write_text("FIXTURE_TOKEN=synthetic-home-a-token\n")
    (tmp_path / ".env").symlink_to(other)
    with pytest.raises(RemoteError, match="profile_secret_unavailable"):
        profile_token(tmp_path, "FIXTURE_TOKEN")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://user:password@example.com",
        "https://example.com/path",
        "https://example.com?token=bad",
        "https://example.com#bad",
    ],
)
def test_transport_rejects_unsafe_origins(tmp_path, url):
    with pytest.raises(RemoteError):
        RemoteClient(tmp_path, {"remote_url": url, "remote_secret_ref": "FIXTURE_TOKEN"})


@pytest.mark.parametrize("context", [False])
def test_unsupported_and_primary_guard_before_any_transport(context):
    class NoTransport:
        def capabilities(self):
            pytest.fail("non-primary mutation issued transport")

        def call(self, *_):
            pytest.fail("non-primary mutation issued transport")

    for operation in ("put", "remove", "promote", "multi_put"):
        result = json.loads(
            tool_call(
                NoTransport(), context, "nachos_remote", {"operation": operation, "arguments": {}}
            )
        )
        assert result["error"] == "primary_only"
    assert (
        json.loads(tool_call(NoTransport(), True, "nachos_history_search", {}))["error"]
        == "unsupported"
    )


def test_local_remote_local_rollback_retains_store_and_local_only_files(tmp_path, monkeypatch):
    # Do not consult host config; this unit exercises unchanged local storage and public tools.
    def load(provider, _home):
        provider._cfg.update({"embeddings": "off", "capture": "off"})

    monkeypatch.setattr(NachosMemoryProvider, "_load_config", load)
    local = NachosMemoryProvider()
    local.initialize("local-session", hermes_home=str(tmp_path))
    result = json.loads(
        local.handle_tool_call(
            "nachos_memory_put", {"title": "Local sentinel", "body": "LOCAL-ONLY-BODY"}
        )
    )
    assert "error" not in result
    local.shutdown()
    files = {
        p: p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file() and not p.name.endswith(("-wal", "-shm"))
    }
    monkeypatch.setattr(RemoteClient, "capabilities", lambda _: {})
    monkeypatch.setattr("nachos_hermes.memory_provider.hermes_redactor", lambda: lambda s: s)
    (tmp_path / ".env").write_text("FIXTURE_TOKEN=synthetic-profile-token\n")
    config = tmp_path / "nachos" / "config.json"
    remote_config = {
        "mode": "remote",
        "remote_url": "https://example.invalid",
        "remote_secret_ref": "FIXTURE_TOKEN",
    }
    config.write_text(json.dumps(remote_config))
    # Any local store/embedding constructor here is a regression.
    monkeypatch.setattr(
        NachosMemoryProvider, "_build_service", lambda *_: pytest.fail("remote built local corpus")
    )
    remote = NachosMemoryProvider()
    remote.initialize("remote-session", hermes_home=str(tmp_path))
    assert remote._service is None
    assert "LOCAL-ONLY-BODY" not in remote.system_prompt_block()
    assert remote.backup_paths() == []
    checkpoint = remote.on_pre_compress([{"role": "user", "content": "LOCAL-CHECKPOINT"}])
    assert "Remote history search is unsupported" in checkpoint
    assert remote.on_pre_compress([{"role": "user", "content": "LOCAL-CHECKPOINT"}]) == checkpoint
    assert "Unsupported" in remote.revert_text("anything")
    assert json.loads(remote.handle_tool_call("nachos_memory_put", {}))["error"] == "unsupported"
    for path, content in files.items():
        assert path.read_bytes() == content
    remote.shutdown()
    monkeypatch.undo()
    monkeypatch.setattr(NachosMemoryProvider, "_load_config", load)
    config.write_text('{"mode":"local","embeddings":"off","capture":"off"}')
    restored = NachosMemoryProvider()
    restored.initialize("restored", hermes_home=str(tmp_path))
    recalled = json.loads(
        restored.handle_tool_call("nachos_memory_recall", {"key": "local-sentinel"})
    )
    assert recalled["body"] == "LOCAL-ONLY-BODY"
    restored.shutdown()


def test_supported_setup_writes_reference_not_material(tmp_path):
    provider = NachosMemoryProvider()
    provider.save_config(
        {
            "mode": "remote",
            "remote_url": "https://example.invalid",
            "remote_secret_ref": "FIXTURE_TOKEN",
        },
        str(tmp_path),
    )
    values = json.loads((tmp_path / "nachos" / "config.json").read_text())
    assert values == {
        "mode": "remote",
        "remote_url": "https://example.invalid",
        "remote_secret_ref": "FIXTURE_TOKEN",
    }
    assert any(field["key"] == "mode" for field in provider.get_config_schema())


def test_setup_rejects_unknown_mode_without_write(tmp_path):
    with pytest.raises(ValueError, match="Unknown Nachos memory mode"):
        NachosMemoryProvider().save_config({"mode": "typo"}, str(tmp_path))
    assert not (tmp_path / "nachos").exists()
