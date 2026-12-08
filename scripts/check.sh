#!/usr/bin/env bash
# One-shot code-quality gate, shared by the pre-commit hook and CI:
#   ruff check -> ruff format --check -> mypy -> vulture -> xenon -> pylint duplicate-code -> pytest
# Config lives in pyproject.toml ([tool.ruff], [tool.mypy], [tool.vulture], [tool.pylint]); xenon's
# thresholds are the flags below (xenon has no config file).
#
#   bash scripts/check.sh            # run every check, stop at the first failure
#   NACHOS_REQUIRE_BROWSER=1 NACHOS_BROWSER_PYTHON=/path/to/python-with-playwright \
#       bash scripts/check.sh        # also run the real-browser viewer gate (scripts/browser_gate.sh)
#
# Install the frozen standalone tools with:
#   uv sync --frozen --project tests/contributor-tooling
# Includes the package under test editable; never joins the runtime workspace.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

command -v uv >/dev/null 2>&1 || { echo "uv is required for frozen contributor tooling" >&2; exit 2; }
uv sync --frozen --project "$ROOT/tests/contributor-tooling"
PY="$ROOT/tests/contributor-tooling/.venv/bin/python"
if [ ! -x "$PY" ]; then
    PY="$ROOT/tests/contributor-tooling/.venv/Scripts/python.exe"
fi

SRC_DIRS=(nachos_core nachos_hermes plugins tools)
LINT_PATHS=(__init__.py bench nachos_core nachos_hermes plugins tests tools)

# Missing tools are a hard failure, never a silent skip.
missing=()
for tool in ruff mypy vulture radon xenon pylint pytest; do
    "$PY" -m "$tool" --version >/dev/null 2>&1 || missing+=("$tool")
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "ERROR: missing dev tools: ${missing[*]}" >&2
    echo "  Install the frozen set: uv sync --frozen --project tests/contributor-tooling" >&2
    exit 1
fi

step() { echo; echo "── $* ──"; }

step "ruff check (lint)"
"$PY" -m ruff check "${LINT_PATHS[@]}"

step "ruff format --check"
"$PY" -m ruff format --check "${LINT_PATHS[@]}"

step "mypy (type check; config in [tool.mypy], python_version 3.9)"
"$PY" -m mypy

step "vulture (dead code, min_confidence from pyproject)"
"$PY" -m vulture

step "radon (report: blocks rated C or worse, average complexity, modules below B)"
"$PY" -m radon cc -nc "${SRC_DIRS[@]}"
"$PY" -m radon cc -a "${SRC_DIRS[@]}" | tail -n 2
"$PY" -m radon mi -n B "${SRC_DIRS[@]}"

step "xenon (gate: no block worse than C, no module worse than B, average A)"
"$PY" -m xenon --max-absolute C --max-modules B --max-average A "${SRC_DIRS[@]}"

step "pylint duplicate-code (min-similarity-lines from pyproject)"
# The standalone browser project's virtualenv is tooling, not test source.
"$PY" -m pylint --disable=all --enable=duplicate-code --ignore=.venv "${SRC_DIRS[@]}" tests

step "pytest"
PYTEST_ARGS=(tests -q)
if [ "${NACHOS_REQUIRE_BROWSER:-}" = "1" ]; then
    # The browser gate below runs these under the browser-capable interpreter.
    PYTEST_ARGS+=(--ignore=tests/browser --ignore=tests/test_viewer_core_node.py)
fi
"$PY" -m pytest "${PYTEST_ARGS[@]}"

step "browser gate"
if [ "${NACHOS_REQUIRE_BROWSER:-}" = "1" ]; then
    bash scripts/browser_gate.sh
    BROWSER_STATUS="browser gate passed"
else
    BROWSER_STATUS="BROWSER GATE NOT RUN"
    echo "!!!! BROWSER GATE NOT RUN (set NACHOS_REQUIRE_BROWSER=1) !!!!"
    echo "     Viewer browser tests were skipped; this is NOT a pass for the viewer."
fi

echo
echo "── all checks passed (${BROWSER_STATUS}) ──"
