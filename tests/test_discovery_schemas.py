"""Registration precedes profile binding; schema inspection must stay inert."""

from pathlib import Path

import pytest

from nachos_hermes.memory_provider import NachosMemoryProvider
from nachos_hermes.remote import REMOTE_SCHEMA, RemoteClient

LOCAL_NAMES = {
    "nachos_memory_recall",
    "nachos_memory_put",
    "nachos_memory_remove",
    "nachos_history_search",
    "nachos_memory_reconcile",
}


def test_uninitialized_schema_union_does_not_resolve_profile_or_initialize(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("schema inspection resolved a profile, secret, store or client")

    provider = NachosMemoryProvider()
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(NachosMemoryProvider, "_resolve_home", forbidden)
    monkeypatch.setattr(NachosMemoryProvider, "_build_service", forbidden)
    monkeypatch.setattr(RemoteClient, "__init__", forbidden)
    monkeypatch.setattr("nachos_hermes.remote.profile_token", forbidden)
    first = provider.get_tool_schemas()
    assert {schema["name"] for schema in first} == LOCAL_NAMES | {"nachos_remote"}
    assert first[-1] == REMOTE_SCHEMA
    assert provider.get_tool_schemas() == first
    assert provider._hermes_home is None
    assert provider._remote is None
    assert provider._service is None


def test_initialized_local_schema_surface_stays_local(tmp_path):
    provider = NachosMemoryProvider()
    provider.save_config({"embeddings": "off", "capture": "off"}, str(tmp_path))
    try:
        provider.initialize("schema-fixture", hermes_home=str(tmp_path))
        assert {schema["name"] for schema in provider.get_tool_schemas()} == LOCAL_NAMES
    finally:
        provider.shutdown()
