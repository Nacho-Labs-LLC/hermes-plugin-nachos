"""Check a clean installed wheel or native selected interpreter against source metadata.

Run outside the source cwd: python /source/tests/release_identity.py --source /source
For native admission also pass --cli-show /path/to/actual-plugins-show-output.
No source path is inserted into sys.path: imports must come from the installation.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
from pathlib import Path


def identities(source: Path, cli_show: Path | None = None) -> dict[str, str]:
    import nachos_hermes  # noqa: PLC0415 -- inspect the actual selected installation

    project = (source / "pyproject.toml").read_text(encoding="utf-8")
    expected = re.search(r'^version = "([^"]+)"$', project, re.MULTILINE)
    assert expected is not None
    result = {
        "project": expected[1],
        "distribution": importlib.metadata.version("hermes-plugin-nachos"),
        "module": nachos_hermes.__version__,
    }
    for name in ("plugin.yaml", "plugins/memory/nachos/plugin.yaml"):
        match = re.search(
            r"^version: (.+)$", (source / name).read_text(encoding="utf-8"), re.MULTILINE
        )
        assert match is not None, name
        result[name] = match[1].strip()
    if cli_show is not None:
        match = re.search(r"nachos v([0-9.]+)", cli_show.read_text(encoding="utf-8"))
        assert match is not None, "native plugins show did not identify nachos"
        result["native_cli"] = match[1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cli-show", type=Path)
    args = parser.parse_args()
    actual = identities(args.source, args.cli_show)
    expected = actual["project"]
    mismatches = {name: version for name, version in actual.items() if version != expected}
    print(json.dumps({"expected": expected, "actual": actual, "mismatches": mismatches}))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
