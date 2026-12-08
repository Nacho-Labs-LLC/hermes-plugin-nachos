"""Full native PM regression; run with the installed core's Python, not pytest.

python tests/native_pm_admission.py --core /path/to/hermes --source file:///repo \
    --ref FULL_COMMIT --home NEW_DISPOSABLE_HOME
No pip fallback, no solver flags, no live home. Works on Linux and Windows.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def probe(core: Path, home: Path) -> None:
    sys.path.insert(0, str(core))
    from agent.memory_manager import MemoryManager  # noqa: PLC0415 -- selected core only

    from plugins.memory import load_memory_provider  # noqa: PLC0415 -- selected core only

    assert importlib.metadata.version("hermes-plugin-nachos") == "0.8.1"
    provider = load_memory_provider("nachos", register_skills=False)
    assert provider is not None
    module_file = sys.modules[type(provider).__module__].__file__
    assert module_file is not None
    module = Path(module_file).resolve()
    # Native catalog loading may prefer the admitted home plugin over its PM snapshot.
    assert module.is_relative_to(home / "installs") or module.is_relative_to(
        home / "plugins/nachos"
    ), module
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all("native-pm-admission", hermes_home=str(home), agent_context="primary")
    assert (home / "nachos" / "memory.db").is_file()
    result = json.loads(
        manager.handle_tool_call(
            "nachos_memory_put",
            {"title": "Native PM admission", "body": "Disposable native PM admission marker"},
            hermes_home=str(home),
        )
    )
    assert "error" not in result, result
    recall = json.loads(
        manager.handle_tool_call(
            "nachos_memory_recall",
            {"query": "Disposable native PM admission marker"},
            hermes_home=str(home),
        )
    )
    assert "error" not in recall, recall
    assert "Disposable native PM admission marker" in json.dumps(recall), recall
    manager.shutdown_all()
    print(json.dumps({"version": "0.8.1", "loaded_provider": str(module), "new_store": True}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--source")
    parser.add_argument("--ref")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    core, home = args.core.resolve(), args.home.resolve()
    if args.probe:
        probe(core, home)
        return
    if not args.ref or not re.fullmatch(r"[0-9a-f]{40}", args.ref) or not args.source:
        parser.error("--source and a full immutable --ref are required")
    home.mkdir(parents=True, exist_ok=False)
    (home / "config.yaml").write_text("memory:\n  provider: nachos\n", encoding="utf-8")
    (home / "nachos").mkdir()
    (home / "nachos/config.json").write_text(
        json.dumps(
            {"store": "sqlite", "shared_store": "off", "embeddings": "off", "capture": "off"}
        ),
        encoding="utf-8",
    )
    # Keep inherited worker/delegation fences; only the disposable home changes.
    env = os.environ.copy()
    env.update(HERMES_HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
    command = [
        sys.executable,
        "-m",
        "hermes_cli.main",
        "plugins",
        "install",
        args.source,
        "--ref",
        args.ref,
        "--force",
        "--yes-deps",
        "--enable",
    ]
    subprocess.run(command, cwd=core, env=env, check=True, timeout=1800)
    git = shutil.which("git")
    assert git is not None
    actual = subprocess.check_output(
        [git, "-C", str(home / "plugins/nachos"), "rev-parse", "HEAD"], text=True
    ).strip()
    assert actual == args.ref, (actual, args.ref)
    facts_files = list((home / "installs").glob("*/facts.json"))
    assert len(facts_files) == 1, facts_files
    facts = json.loads(facts_files[0].read_text(encoding="utf-8"))
    selected = Path(facts["packages"]["venv"]["environment"]).resolve()
    assert selected.is_relative_to(home / "installs"), selected
    python = selected / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    show = subprocess.check_output(
        [sys.executable, "-m", "hermes_cli.main", "plugins", "show", "nachos"],
        cwd=core,
        env=env,
        text=True,
        timeout=90,
    )
    print(show, flush=True)
    show_path = home / "release-identity-cli-show.txt"
    show_path.write_text(show, encoding="utf-8")
    subprocess.run(
        [
            str(python),
            str(Path(__file__).with_name("release_identity.py")),
            "--source",
            str(home / "plugins/nachos"),
            "--cli-show",
            str(show_path),
        ],
        cwd=home,
        env=env,
        check=True,
        timeout=90,
    )
    subprocess.run(
        [
            str(python),
            str(Path(__file__).resolve()),
            "--core",
            str(core),
            "--home",
            str(home),
            "--probe",
        ],
        cwd=home,
        env=env,
        check=True,
        timeout=90,
    )
    print(json.dumps({"native_pm": True, "ref": actual, "selected": str(selected)}))


if __name__ == "__main__":
    main()
