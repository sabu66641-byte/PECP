"""CLI entry point for PECP's API-independent unified runtime."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pecp.runtime import PECPRuntime


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one bounded PECP self-development cycle")
    parser.add_argument("--once", action="store_true", help="Run one cycle (default)")
    parser.add_argument("--offline", action="store_true", help="Deprecated compatibility flag; internal runtime is always API-independent")
    parser.add_argument("--memory", default="data/pecp_memory.jsonl")
    parser.add_argument("--max-proposals", type=int, default=2)
    args = parser.parse_args()
    try:
        result = PECPRuntime(args.memory).run_once(args.max_proposals)
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"runtime": "PECP_INTERNAL", "status": "failed", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
