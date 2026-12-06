"""CLI entry point for PECP's API-independent, persistent runtime."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pecp.continuity import ContinuousRunner
from pecp.runtime import PECPRuntime


def _emit(report: dict) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PECP's internal continual-learning and governance runtime"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run one bounded cycle (default)")
    mode.add_argument("--continuous", action="store_true", help="Run until SIGINT/SIGTERM")
    parser.add_argument("--memory", default="data/pecp_memory.jsonl")
    parser.add_argument("--max-proposals", type=int, default=2)
    parser.add_argument("--interval", type=float, default=60.0, help="Seconds between continuous cycles")
    parser.add_argument("--max-cycles", type=int, help="Optional finite cycle limit for service checks")
    parser.add_argument("--research-query", action="append", default=[], help="Explicitly observe public research metadata for this query; may be repeated")
    parser.add_argument("--research-providers", default="openalex,crossref,arxiv,github", help="Comma-separated public provider IDs")
    args = parser.parse_args()
    if args.continuous and args.research_query:
        parser.error("--research-query is supported in one-shot mode only")

    try:
        runtime = PECPRuntime(args.memory)
        if args.continuous:
            stop_event = threading.Event()

            def request_stop(_signum, _frame):
                stop_event.set()

            signal.signal(signal.SIGINT, request_stop)
            signal.signal(signal.SIGTERM, request_stop)
            runner = ContinuousRunner(
                runtime,
                interval_seconds=args.interval,
                max_backoff_seconds=max(900.0, args.interval),
                max_proposals=args.max_proposals,
            )

            def on_report(report: dict) -> None:
                # Idle polls are intentionally quiet; only state-changing cycles
                # need to produce persistent service logs.
                if report.get("status") != "idle":
                    _emit(report)

            def on_error(exc: Exception, delay: float) -> None:
                print(
                    json.dumps({
                        "runtime": "PECP_INTERNAL",
                        "status": "retrying_transient_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "retry_in_seconds": delay,
                    }, ensure_ascii=False),
                    file=sys.stderr,
                    flush=True,
                )

            result = runner.run(
                stop_event=stop_event,
                max_cycles=args.max_cycles,
                on_report=on_report,
                on_error=on_error,
            )
            _emit(result)
            return 0

        research = []
        if args.research_query:
            providers = tuple(
                item.strip() for item in args.research_providers.split(",") if item.strip()
            )
            if not providers:
                raise ValueError("at_least_one_research_provider_required")
            research = [
                runtime.observe_public_research(query, providers=providers)
                for query in args.research_query
            ]
        result = runtime.run_once(max_proposals=args.max_proposals)
        if research:
            result["public_research_observations"] = research
        _emit(result)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        _emit({"runtime": "PECP_INTERNAL", "status": "failed", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
