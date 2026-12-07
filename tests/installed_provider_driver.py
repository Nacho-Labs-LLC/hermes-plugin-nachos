"""Finite JSON driver for a real installed Hermes host, never a source provider import.

Run only from the isolated wheel environment prepared for installed_discovery.mjs.
The test caller supplies a newly created synthetic HERMES_HOME.
"""

import importlib.metadata
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider

from plugins.memory import (
    find_provider_entry_point,
    list_memory_provider_names,
    load_memory_provider,
)


def forbidden(*_args, **_kwargs):
    raise AssertionError("Schema inspection performed profile/config/secret/client/network work")


def inspect_schemas(provider):
    # These traps are active only during schema inspection, not ordinary host config loading.
    with ExitStack() as stack:
        for target in (
            "pathlib.Path.read_text",
            "builtins.open",
            "socket.socket.connect",
            "socket.create_connection",
            "nachos_hermes.memory_provider.NachosMemoryProvider._resolve_home",
            "nachos_hermes.memory_provider.NachosMemoryProvider._build_service",
            "nachos_hermes.remote.RemoteClient.__init__",
            "nachos_hermes.remote.profile_token",
        ):
            stack.enter_context(patch(target, forbidden))
        return provider.get_tool_schemas()


def initialize(request):
    assert "nachos" in list_memory_provider_names()
    entry = find_provider_entry_point("nachos")
    assert entry.value == "nachos_hermes.memory_provider:register"
    provider = load_memory_provider("nachos", register_skills=False)
    assert isinstance(provider, MemoryProvider)
    module = sys.modules[type(provider).__module__]
    distribution = importlib.metadata.distribution("hermes-plugin-nachos")
    package_path = Path(distribution.locate_file("nachos_hermes/memory_provider.py")).resolve()
    assert package_path == Path(module.__file__).resolve()
    assert Path(sys.prefix).resolve() in package_path.parents, "not an installed wheel environment"
    assert provider._remote is None
    assert provider._service is None
    assert provider._hermes_home is None
    before = inspect_schemas(provider)
    manager = MemoryManager()
    # Actual host order; no private map refresh or direct provider dispatch.
    manager.add_provider(provider)
    routes = sorted(manager.get_all_tool_names())
    assert manager.initialize_for_agent(
        session_id="installed-discovery-fixture",
        hermes_home=request["home"],
        agent_context=request.get("context", "primary"),
    )
    return manager, {
        "ready": True,
        "version": distribution.version,
        "entry_point": entry.value,
        "module": str(package_path),
        "schemas_before": [schema["name"] for schema in before],
        "routes_before": routes,
        "routes_after": sorted(manager.get_all_tool_names()),
        "injected": [schema["name"] for schema in manager.get_all_tool_schemas()],
        "local_service": provider._service is not None,
        "remote_client": provider._remote is not None,
    }


def main():
    manager = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            assert request["home"] == os.environ["HERMES_HOME"]
            if request["action"] == "init":
                assert manager is None
                manager, response = initialize(request)
            elif request["action"] == "tool":
                assert manager is not None
                response = json.loads(
                    manager.handle_tool_call(
                        request["name"], request["args"], hermes_home=request["home"]
                    )
                )
            elif request["action"] == "prefetch":
                assert manager is not None
                response = {"recall": manager.prefetch_all(request["query"])}
            else:
                raise ValueError("unsupported driver action")
            print(json.dumps(response), flush=True)
    finally:
        if manager is not None:
            manager.shutdown_all()


if __name__ == "__main__":
    main()
