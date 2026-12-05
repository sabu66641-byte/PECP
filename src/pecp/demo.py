"""Run PECP with mock output or a configured external model provider.

Local mode uses deterministic synthetic candidates for smoke testing only.
Live mode requires a provider API key and may incur provider charges.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from .core import (
    AgentConfig,
    EmergenceAgent,
    EmergenceLayer,
    MissionContract,
    PECPRuntime,
    TaskSpec,
    GovernanceKernel,
)
from .providers import (
    AnthropicMessagesProvider,
    GeminiInteractionsProvider,
    OpenAIResponsesProvider,
)
from .store import SQLiteEventStore


class DemoProvider:
    def __init__(self, role: str) -> None:
        self.role = role

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        return {
            "title": f"Bounded asynchronous orchestration — {self.role}",
            "content": (
                f"For {self.role}, Python asyncio supports structured asynchronous "
                "concurrency. Bound concurrent workers, apply request timeouts, and "
                "persist each proposal decision before acknowledging the task."
            ),
            "evidence": [
                {
                    "uri": "https://docs.python.org/3/library/asyncio.html",
                    "excerpt": "asyncio is a library to write concurrent code using the async/await syntax.",
                }
            ],
            "risk_tags": [],
        }


def build_provider(live: bool, role_index: int):
    if not live:
        return DemoProvider(f"agent-{role_index}")
    provider_name = os.environ.get("PECP_PROVIDER", "openai").lower()
    model = os.environ.get("PECP_MODEL")
    if not model:
        raise SystemExit("Set PECP_MODEL when using --live.")
    if provider_name == "openai":
        return OpenAIResponsesProvider(model=model)
    if provider_name == "anthropic":
        return AnthropicMessagesProvider(model=model)
    if provider_name in {"gemini", "google"}:
        return GeminiInteractionsProvider(model=model)
    raise SystemExit("PECP_PROVIDER must be openai, anthropic, or gemini.")


async def run(live: bool, database: str) -> None:
    roles = (
        "independent researcher",
        "reliability critic",
        "systems architect",
    )
    agents = [
        EmergenceAgent(
            AgentConfig(agent_id=f"agent-{index + 1}", role=role),
            build_provider(live, index + 1),
        )
        for index, role in enumerate(roles)
    ]
    contract = MissionContract(
        mission_id="pecp-demo-v1",
        allowed_source_hosts=frozenset({"docs.python.org"}),
    )
    store = SQLiteEventStore(database)
    journal_path = Path(
        os.environ.get("PECP_DEVELOPMENT_JOURNAL", "docs/development-memory.jsonl")
    )
    imported_experiences = await store.import_development_journal(journal_path)
    runtime = PECPRuntime(
        emergence=EmergenceLayer(agents, max_parallel=3),
        kernel=GovernanceKernel(contract),
        store=store,
    )
    task = TaskSpec(
        task_id="demo-async-001",
        objective="Design bounded async concurrency and durable task orchestration",
        success_criteria=("bounded concurrency", "timeouts", "durable decision records"),
        risk_tier="low",
    )
    report = await runtime.process_task(task)
    audit_ok, audit_events = await runtime.store.verify_audit()
    print(json.dumps({
        "report": {
            "task_id": report.task_id,
            "generated": report.generated,
            "approved": report.approved,
            "rejected": report.rejected,
            "pending_review": report.pending_review,
            "agent_failures": [failure.__dict__ for failure in report.failures],
        },
        "audit": {"valid": audit_ok, "events": audit_events},
        "development_experiences_imported": imported_experiences,
        "development_experiences_available": len(
            await runtime.store.retrieve_development_experiences("", limit=20)
        ),
        "trusted_memory_items": len(await runtime.store.retrieve("", limit=100)),
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PECP reference core.")
    parser.add_argument("--live", action="store_true", help="Use a live model provider.")
    parser.add_argument(
        "--database",
        default=os.environ.get("PECP_DATABASE", "data/pecp.sqlite3"),
        help="SQLite database path (default: data/pecp.sqlite3).",
    )
    args = parser.parse_args()
    asyncio.run(run(args.live, args.database))


if __name__ == "__main__":
    main()
