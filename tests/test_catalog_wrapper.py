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
        "ruff": "0.17.6",
        "vulture": "2.16",
        "radon": "6.0.1",
        "xenon": "0.9.3",
        "pylint": "4.1.5",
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
    assert "playwright==1.65.3" in browser["project"]["dependencies"]
    driver = next(p for p in lock["package"] if p["name"] == "playwright")
    assert driver["version"] == "1.65.3"
    assert all(w["hash"].startswith("sha256:") for w in driver["wheels"])
    workflow = (ROOT / ".github/workflows/release-gate.yml").read_text(encoding="utf-8")
    assert "uv sync --frozen --project tests/browser-tooling" in workflow
    assert "bash scripts/browser_gate.sh" in workflow
    assert "tests/native_pm_admission.py" in workflow


def test_tooling_records_preserve_reviewed_dependency_refresh_custody():
    """Freeze ALL reviewed refresh records/branches, including edges and hashes.

    PR22 established exact original relocation custody at 869fddae. The approved
    dependency refresh intentionally advances the secure browser and contributor
    graphs; these digests now bind that complete new baseline, not historical
    versions. Canonical JSON is sorted by (name, version). Only virtual project
    and editable runtime records are excluded; pip/setuptools are now bound too.
    Isolation/security assertions above remain independent of this version oracle.
    This is self-contained in source CI; no network or local Git history needed.
    """
    import hashlib  # noqa: PLC0415 -- test-only lock oracle
    import json  # noqa: PLC0415 -- test-only lock oracle

    import tomllib  # noqa: PLC0415 -- contributor checks run on Python 3.11+

    expected = {
        "browser-tooling": "410026fda315b8e7f2ecd07f834f8bd8ef243757235e0700de38efc1e6e537ef",
        "contributor-tooling": "bdcd87c6465768915d121fa0e05a93a6eef950a2a24f6dc4836dc91a59207d60",
    }
    exclusions = {
        "browser-tooling": {"nachos-browser-tooling"},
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


def test_frozen_checker_explicitly_supports_public_python_floor(tmp_path):
    """A newer mypy must not silently ignore the advertised Python 3.9 target."""
    # The root config selects files, which conflicts with an inline probe. Test
    # the frozen checker's supported targets independently of source selection.
    config = tmp_path / "mypy.ini"
    config.write_text("[mypy]\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(config),
            "--python-version",
            "3.9",
            "-c",
            "value: int = 1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "not supported" not in result.stdout + result.stderr
