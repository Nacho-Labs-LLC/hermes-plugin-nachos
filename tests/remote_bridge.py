"""Deterministic JSON-line driver for the actual installed Hermes provider hooks.

Only explicit disposable homes supplied on stdin; no host configuration lookup in remote mode.
"""

import json
import sys
from pathlib import Path

from agent.memory_provider import MemoryProvider

from nachos_hermes.memory_provider import NachosMemoryProvider

provider = None
for line in sys.stdin:
    request = json.loads(line)
    try:
        action = request["action"]
        if action == "init":
            provider = NachosMemoryProvider()
            assert isinstance(provider, MemoryProvider)
            provider.initialize(
                "stage2-fixture-session",
                hermes_home=request["home"],
                agent_context=request.get("context", "primary"),
            )
            assert provider._service is None, "remote path constructed local service"
            response = {"ready": True, "tools": provider.get_tool_schemas()}
        elif action == "tool":
            response = json.loads(
                provider.handle_tool_call(request.get("name", "nachos_remote"), request["args"])
            )
        elif action == "prompt":
            response = {"prompt": provider.system_prompt_block()}
        elif action == "prefetch":
            response = {"recall": provider.prefetch(request["query"])}
        elif action == "checkpoint":
            provider.on_pre_compress([{"role": "user", "content": "LOCAL-CHECKPOINT-SENTINEL"}])
            response = {
                "local": bool(
                    list((Path(request["home"]) / "nachos" / "snapshots").rglob("*.json"))
                )
            }
        else:
            raise ValueError("unsupported driver action")
        print(json.dumps(response), flush=True)
    except Exception as error:
        # Class only; never emit config/credentials or arbitrary exception payloads.
        print(json.dumps({"driver_error": type(error).__name__}), flush=True)
