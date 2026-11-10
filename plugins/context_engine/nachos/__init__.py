"""Drop-in compatibility shim for the packaged Nachos context engine.

Was previously a full standalone copy of NachosContextEngine — duplicated,
not symlinked, so edits to nachos_hermes/context_engine.py silently never
reached catalog/directory installs. Converted to a thin shim (mirroring
plugins/memory/nachos/__init__.py's existing pattern) so there is exactly
ONE implementation regardless of install path.
"""

import sys
from pathlib import Path

# A legacy directory install exposes this directory but not the repository
# root. Resolve the symlinked source path so the packaged implementation and
# nachos_core remain importable in that supported compatibility mode.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nachos_hermes.context_engine import (  # noqa: E402, F401
    NachosContextEngine,
    register,
)
