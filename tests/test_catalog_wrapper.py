"""Catalog-root registration contracts for Nachos."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Collector:
    def __init__(self):
        self.memory = []
        self.commands = []

    def register_memory_provider(self, provider):
        self.memory.append(provider)

    def register_command(self, name, *_args, **_kwargs):
        self.commands.append(name)


def test_catalog_root_registers_memory_only():
    """A catalog directory install exposes the memory provider."""
    module_path = ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location("nachos_catalog_root", module_path)

    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    collector = Collector()
    module.register(collector)

    assert [provider.name for provider in collector.memory] == ["nachos"]
    assert "nachos-memory-status" in set(collector.commands)


def test_catalog_root_imports_without_plugin_root_on_sys_path():
    """The directory loader can import the root package without a path shim."""
    script = f"""
import importlib.util
import pathlib
import sys

root = pathlib.Path(r'''{ROOT}''')
python_root = pathlib.Path(sys.base_prefix)
sys.path = [
    entry for entry in sys.path if pathlib.Path(entry).is_relative_to(python_root)
]
spec = importlib.util.spec_from_file_location(
    'nachos_catalog_root', root / '__init__.py', submodule_search_locations=[str(root)]
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_all_contributor_tools_are_outside_runtime_workspace():
    """Native PM resolves every root group, not just installed groups."""
    import tomllib  # noqa: PLC0415 -- contributor checks run on Python 3.11+

    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    tooling = ROOT / "tests/contributor-tooling"
    project = tomllib.loads((tooling / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((tooling / "uv.lock").read_text(encoding="utf-8"))
    runtime_lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert not root.get("dependency-groups")
    assert not root.get("tool", {}).get("uv", {}).get("workspace")
    assert {p["name"] for p in runtime_lock["package"]} == {"hermes-plugin-nachos"}
    assert project["tool"]["uv"]["package"] is False
    expected = {
        "build": "1.6.1",
        "pytest": "9.2.0",
        "ruff": "0.17.4",
        "vulture": "2.16",
        "radon": "6.0.1",
        "xenon": "0.9.3",
        "pylint": "4.1.3",
        "mypy": "1.19.1",
    }
    resolved = {p["name"]: p["version"] for p in lock["package"]}
    assert all(resolved[name] == version for name, version in expected.items())
    assert '"pytest>=9.0.3,<10"' in (tooling / "pyproject.toml").read_text()
    script = (ROOT / "scripts/check.sh").read_text()
    assert 'uv sync --frozen --project "$ROOT/tests/contributor-tooling"' in script
    workflow = (ROOT / ".github/workflows/release-gate.yml").read_text()
    assert "uv sync --frozen --project tests/contributor-tooling" in workflow


def test_browser_tooling_is_not_a_runtime_workspace_member():
    """uv resolves all member groups, even ones sync does not install."""
    import tomllib  # noqa: PLC0415 -- contributor checks run on Python 3.11+

    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    tooling = ROOT / "tests/browser-tooling"
    browser = tomllib.loads((tooling / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((tooling / "uv.lock").read_text(encoding="utf-8"))
    runtime_lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert "browser" not in root.get("dependency-groups", {})
    assert "workspace" not in root.get("tool", {}).get("uv", {})
    assert "playwright" not in {p["name"] for p in runtime_lock["package"]}
    assert browser["tool"]["uv"]["package"] is False
    assert "playwright==1.64.1" in browser["project"]["dependencies"]
    driver = next(p for p in lock["package"] if p["name"] == "playwright")
    assert driver["version"] == "1.64.1"
    assert all(w["hash"].startswith("sha256:") for w in driver["wheels"])
    workflow = (ROOT / ".github/workflows/release-gate.yml").read_text(encoding="utf-8")
    assert "uv sync --frozen --project tests/browser-tooling" in workflow
    assert "bash scripts/browser_gate.sh" in workflow
    assert "tests/native_pm_admission.py" in workflow


def test_relocated_transitive_records_preserve_original_artifact_custody():
    """Freeze ALL original records/branches, including versions, edges and hashes.

    Digests are of canonical JSON package records from original remote
    94daa9fd0ba925f34c35939fd3670bbea598d056:uv.lock, sorted by (name, version).
    Not the intermediate isolation checkpoint, which already had browser drift.
    The standalone virtual projects/editable runtime and new pip/setuptools are
    excluded explicitly; adding/removing/upgrading any other record must fail.
    This is self-contained in source CI; no network or local Git history needed.
    """
    import hashlib  # noqa: PLC0415 -- test-only lock oracle
    import json  # noqa: PLC0415 -- test-only lock oracle

    import tomllib  # noqa: PLC0415 -- contributor checks run on Python 3.11+

    expected = {
        "browser-tooling": "3580c53eac35549755e5829ced3e58d2c26ad695953ce12f170ed07a5251930e",
        "contributor-tooling": "25c80d15661d1835621fdc014895d198407fca0f3283b75b277bd3688cbb21d7",
    }
    exclusions = {
        "browser-tooling": {"nachos-browser-tooling", "pip", "setuptools"},
        "contributor-tooling": {"nachos-contributor-tooling", "hermes-plugin-nachos"},
    }
    for project, digest in expected.items():
        lock = tomllib.loads((ROOT / "tests" / project / "uv.lock").read_text())
        records = sorted(
            [p for p in lock["package"] if p["name"] not in exclusions[project]],
            key=lambda p: (p["name"], p["version"]),
        )
        serialized = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(serialized).hexdigest() == digest, project
