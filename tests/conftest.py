"""Pytest configuration ensuring project root path and native DLL initialization order."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import sklearn early on Windows before other native extensions fragment DLL init space
import sklearn  # noqa: F401, E402
