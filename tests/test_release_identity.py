"""Source/docs guard; clean-wheel and real CLI coverage use release_identity.py."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DRIVER = ROOT / "tests/release_identity.py"


def test_current_release_metadata():
    result = subprocess.run(
        [sys.executable, str(DRIVER), "--source", str(ROOT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("name", "old"),
    [("plugin.yaml", "0.8.0"), ("plugins/memory/nachos/plugin.yaml", "0.8.0")],
)
def test_identity_rejects_original_manifest_mismatch(tmp_path, name, old):
    for item in ("pyproject.toml", "plugin.yaml", "plugins/memory/nachos/plugin.yaml"):
        target = tmp_path / item
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / item).read_bytes())
    target = tmp_path / name
    target.write_text(re.sub(r"(?m)^version: .+$", f"version: {old}", target.read_text()))
    result = subprocess.run(
        [sys.executable, str(DRIVER), "--source", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'"{name}": "{old}"' in result.stdout


def test_identity_rejects_original_cli_mismatch(tmp_path):
    show = tmp_path / "show.txt"
    show.write_text("nachos v0.8.0\n")
    result = subprocess.run(
        [sys.executable, str(DRIVER), "--source", str(ROOT), "--cli-show", str(show)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert '"native_cli": "0.8.0"' in result.stdout


def test_candidate_install_docs_distinguish_published_source():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Candidate 0.8.1 is unpublished" in readme
    assert "Version 0.8.0 is the published source release" in readme
    assert "reviewed immutable candidate commit" in readme
    assert "available from the supplied Git source" in readme
    assert "40-character commit" in readme
    assert "CLI rejects tag names in --ref" in readme
    assert "No v0.8.1 tag is available at candidate preparation time" in readme
    assert "94daa9fd0ba925f34c35939fd3670bbea598d056" in readme
    assert "## 0.8.1 (candidate; unpublished)" in changelog
    assert "## 0.8.0 (published source release)" in changelog
    assert "Candidate 0.8.0 is unpublished" not in readme
