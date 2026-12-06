"""Backward-compatible CLI/import shim for the packaged PECP memory kernel."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pecp.memory import JournalIntegrityError, MemoryKernel, main

__all__ = ["JournalIntegrityError", "MemoryKernel", "main"]

if __name__ == "__main__":
    main()
