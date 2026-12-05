"""Durable single-node integration store for PECP.

SQLite is suitable for local development and a single-writer deployment. For
multi-replica production, retain the repository interfaces and move the same
transaction boundaries to PostgreSQL; use a durable broker for task delivery.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import json
import re
import sqlite3
from dataclasses import asdict
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from .core import GovernanceDecision, Proposal, utc_now


class SQLiteEventStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        self._is_memory = self.database_path == ":memory:"
        self._connect_target = (
            f"file:pecp-{uuid4().hex}?mode=memory&cache=shared"
            if self._is_memory else self.database_path
        )
        # A keeper connection keeps a shared in-memory database alive while
        # per-operation connections are opened in worker threads.
        self._memory_keeper = (
            sqlite3.connect(self._connect_target, uri=True)
            if self._is_memory else None
        )
        if not self._is_memory:
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False
        self._initialize_lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._connect_target,
            uri=self._is_memory,
            timeout=15.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=15000")
        if not self._is_memory:
            if not self._initialized:
                connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
        return connection

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def _append_audit(
        self, connection: sqlite3.Connection, event_type: str, entity_id: str, payload: dict[str, Any]
    ) -> None:
        previous = connection.execute(
            "SELECT event_hash FROM audit_events ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous_hash = previous["event_hash"] if previous else "0" * 64
        created_at = utc_now()
        payload_json = self._json(payload)
        hash_input = self._json(
            {
                "previous_hash": previous_hash,
                "event_type": event_type,
                "entity_id": entity_id,
                "payload": payload,
                "created_at": created_at,
            }
        )
        event_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
        connection.execute(
            """INSERT INTO audit_events
               (event_type, entity_id, payload_json, previous_hash, event_hash, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (event_type, entity_id, payload_json, previous_hash, event_hash, created_at),
        )

    def _initialize_sync(self) -> None:
        with closing(self._connect()) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS proposals (
                    proposal_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'candidate',
                    decision_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_proposals_task ON proposals(task_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_proposals_status ON proposals(status);

                CREATE TABLE IF NOT EXISTS memory_items (
                    item_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL UNIQUE REFERENCES proposals(proposal_id),
                    task_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    score REAL NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_task ON memory_items(task_id, created_at);

                CREATE TABLE IF NOT EXISTS development_experiences (
                    experience_id TEXT PRIMARY KEY,
                    workstream TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    observations_json TEXT NOT NULL,
                    actions_json TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    lesson TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_development_experiences_created
                    ON development_experiences(created_at);

                CREATE TABLE IF NOT EXISTS self_model_snapshots (
                    identity_id TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    mission_id TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    snapshot_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(identity_id, generation)
                );
                CREATE INDEX IF NOT EXISTS idx_self_model_identity_generation
                    ON self_model_snapshots(identity_id, generation);

                CREATE TABLE IF NOT EXISTS self_learning_goals (
                    goal_id TEXT PRIMARY KEY,
                    identity_id TEXT NOT NULL,
                    source_generation INTEGER NOT NULL,
                    goal_json TEXT NOT NULL,
                    goal_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(identity_id, source_generation)
                        REFERENCES self_model_snapshots(identity_id, generation)
                );
                CREATE INDEX IF NOT EXISTS idx_self_learning_goals_identity
                    ON self_learning_goals(identity_id, created_at);

                CREATE TABLE IF NOT EXISTS audit_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Migrate the original task_id-primary-key table to run_id identity.
            # This preserves existing records while allowing repeated task IDs.
            task_columns = connection.execute("PRAGMA table_info(task_runs)").fetchall()
            column_names = {row["name"] for row in task_columns}
            if task_columns and "run_id" not in column_names:
                connection.execute("DROP INDEX IF EXISTS idx_task_runs_created")
                connection.execute("ALTER TABLE task_runs RENAME TO task_runs_legacy_v1")
                connection.execute(
                    """CREATE TABLE task_runs (
                        run_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        objective TEXT NOT NULL,
                        report_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    """INSERT INTO task_runs(run_id, task_id, objective, report_json, created_at)
                       SELECT 'legacy-' || task_id, task_id, objective, report_json, created_at
                       FROM task_runs_legacy_v1"""
                )
                connection.execute("DROP TABLE task_runs_legacy_v1")
            elif not task_columns:
                connection.execute(
                    """CREATE TABLE task_runs (
                        run_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        objective TEXT NOT NULL,
                        report_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )"""
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_task_runs_created ON task_runs(created_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_task_runs_task_created ON task_runs(task_id, created_at)"
            )
        self._initialized = True

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._initialize_lock:
            if not self._initialized:
                await asyncio.to_thread(self._initialize_sync)

    def _save_candidate_sync(self, proposal: Proposal) -> None:
        payload = asdict(proposal)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            payload_json = self._json(payload)
            inserted = connection.execute(
                """INSERT OR IGNORE INTO proposals
                   (proposal_id, task_id, agent_id, payload_json, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'candidate', ?, ?)""",
                (
                    proposal.proposal_id,
                    proposal.task_id,
                    proposal.agent_id,
                    payload_json,
                    proposal.created_at,
                    proposal.created_at,
                ),
            ).rowcount
            if not inserted:
                existing = connection.execute(
                    "SELECT payload_json FROM proposals WHERE proposal_id=?",
                    (proposal.proposal_id,),
                ).fetchone()
                if existing is None or existing["payload_json"] != payload_json:
                    connection.rollback()
                    raise ValueError("proposal_id already exists with different content")
            else:
                self._append_audit(
                    connection, "proposal.created", proposal.proposal_id,
                    {"task_id": proposal.task_id, "agent_id": proposal.agent_id},
                )
            connection.commit()

    async def save_candidate(self, proposal: Proposal) -> None:
        await self.initialize()
        await asyncio.to_thread(self._save_candidate_sync, proposal)

    def _commit_decision_sync(self, proposal: Proposal, decision: GovernanceDecision) -> None:
        decision_payload = asdict(decision)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status, payload_json FROM proposals WHERE proposal_id=?",
                (proposal.proposal_id,),
            ).fetchone()
            if row is None:
                connection.rollback()
                raise KeyError(f"unknown proposal: {proposal.proposal_id}")
            if row["status"] != "candidate":
                connection.rollback()
                raise RuntimeError("proposal has already left candidate state")
            if row["payload_json"] != self._json(asdict(proposal)):
                connection.rollback()
                raise ValueError("decision proposal does not match the stored candidate")

            connection.execute(
                "UPDATE proposals SET status=?, decision_json=?, updated_at=? WHERE proposal_id=?",
                (decision.status, self._json(decision_payload), utc_now(), proposal.proposal_id),
            )
            if decision.status == "approved":
                content_hash = hashlib.sha256(proposal.content.encode("utf-8")).hexdigest()
                connection.execute(
                    """INSERT OR IGNORE INTO memory_items
                       (item_id, proposal_id, task_id, title, content, evidence_json,
                        score, content_hash, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        proposal.proposal_id,
                        proposal.proposal_id,
                        proposal.task_id,
                        proposal.title,
                        proposal.content,
                        self._json([asdict(e) for e in proposal.evidence]),
                        decision.score,
                        content_hash,
                        utc_now(),
                    ),
                )
            self._append_audit(
                connection,
                "proposal." + decision.status,
                proposal.proposal_id,
                decision_payload,
            )
            connection.commit()

    async def commit_decision(self, proposal: Proposal, decision: GovernanceDecision) -> None:
        await self.initialize()
        await asyncio.to_thread(self._commit_decision_sync, proposal, decision)

    def _retrieve_sync(self, query: str, limit: int) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            words = re.findall(r"[a-zA-Z0-9_-]{3,}|[\u3040-\u30ff\u3400-\u9fff]{2,}", query.casefold())[:8]
            if words:
                where = " OR ".join(
                    "(title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\')"
                    for _ in words
                )
                params: list[str] = []
                for word in words:
                    escaped = word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    pattern = f"%{escaped}%"
                    params.extend((pattern, pattern))
                rows = connection.execute(
                    f"""SELECT item_id, task_id, title, content, evidence_json, score, created_at
                        FROM memory_items WHERE {where}
                        ORDER BY created_at DESC LIMIT ?""",
                    (*params, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT item_id, task_id, title, content, evidence_json, score, created_at
                       FROM memory_items ORDER BY created_at DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
            return [
                {
                    "item_id": row["item_id"],
                    "task_id": row["task_id"],
                    "title": row["title"],
                    "content": row["content"],
                    "evidence": json.loads(row["evidence_json"]),
                    "score": row["score"],
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    async def retrieve(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        await self.initialize()
        return await asyncio.to_thread(self._retrieve_sync, query, limit)

    def _record_run_sync(
        self, run_id: str, task: dict[str, Any], report: dict[str, Any]
    ) -> None:
        report_json = self._json(report)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT task_id, objective, report_json FROM task_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["task_id"] != task["task_id"]
                    or existing["objective"] != task["objective"]
                    or existing["report_json"] != report_json
                ):
                    connection.rollback()
                    raise ValueError("run_id already exists with different task or report data")
                connection.commit()
                return
            connection.execute(
                """INSERT INTO task_runs(run_id, task_id, objective, report_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (run_id, task["task_id"], task["objective"], report_json, utc_now()),
            )
            self._append_audit(
                connection, "task.completed", run_id,
                {"task_id": task["task_id"], "objective": task["objective"], "report": report},
            )
            connection.commit()

    async def record_run(
        self, task: dict[str, Any], report: dict[str, Any], *, run_id: str | None = None
    ) -> str:
        if not isinstance(task, dict) or not isinstance(report, dict):
            raise ValueError("task and report must be objects")
        if not isinstance(task.get("task_id"), str) or not task["task_id"].strip():
            raise ValueError("task.task_id is required")
        if not isinstance(task.get("objective"), str) or not task["objective"].strip():
            raise ValueError("task.objective is required")
        resolved_run_id = run_id or str(uuid4())
        if not isinstance(resolved_run_id, str) or not resolved_run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        await self.initialize()
        await asyncio.to_thread(self._record_run_sync, resolved_run_id, task, report)
        return resolved_run_id

    def _recent_history_sync(self, limit: int) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT run_id, task_id, objective, report_json, created_at
                   FROM task_runs ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        history = []
        for row in reversed(rows):
            report = json.loads(row["report_json"])
            history.append({
                "content": (
                    f"Prior PECP execution run={row['run_id']} task={row['task_id']} "
                    f"objective={row['objective']} approved={report.get('approved', 0)} "
                    f"rejected={report.get('rejected', 0)} "
                    f"pending_review={report.get('pending_review', 0)} "
                    f"agent_failures={len(report.get('failures', []))}"
                ),
                "run_id": row["run_id"],
                "task_id": row["task_id"],
                "objective": row["objective"],
                "created_at": row["created_at"],
                "report": report,
            })
        return history

    async def recent_history(self, limit: int = 5) -> list[dict[str, Any]]:
        if not 1 <= limit <= 50:
            raise ValueError("history limit must be between 1 and 50")
        await self.initialize()
        return await asyncio.to_thread(self._recent_history_sync, limit)

    def _record_development_experience_sync(self, record: dict[str, Any]) -> None:
        payload = {
            "workstream": record["workstream"],
            "objective": record["objective"],
            "observations": record["observations"],
            "actions": record["actions"],
            "outcome": record["outcome"],
            "lesson": record["lesson"],
            "source_ref": record["source_ref"],
        }
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """SELECT workstream, objective, observations_json, actions_json,
                          outcome, lesson, source_ref
                   FROM development_experiences WHERE experience_id=?""",
                (record["experience_id"],),
            ).fetchone()
            if existing is not None:
                matches = (
                    existing["workstream"] == record["workstream"]
                    and existing["objective"] == record["objective"]
                    and existing["observations_json"] == self._json(record["observations"])
                    and existing["actions_json"] == self._json(record["actions"])
                    and existing["outcome"] == record["outcome"]
                    and existing["lesson"] == record["lesson"]
                    and existing["source_ref"] == record["source_ref"]
                )
                if not matches:
                    connection.rollback()
                    raise ValueError("experience_id already exists with different content")
                connection.commit()
                return
            connection.execute(
                """INSERT INTO development_experiences
                   (experience_id, workstream, objective, observations_json, actions_json,
                    outcome, lesson, source_ref, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record["experience_id"], record["workstream"], record["objective"],
                    self._json(record["observations"]), self._json(record["actions"]),
                    record["outcome"], record["lesson"], record["source_ref"], utc_now(),
                ),
            )
            self._append_audit(
                connection,
                "development.experience_recorded",
                record["experience_id"],
                {
                    "workstream": record["workstream"],
                    "source_ref": record["source_ref"],
                    "lesson_sha256": hashlib.sha256(record["lesson"].encode("utf-8")).hexdigest(),
                    "trust_state": "unverified_observation",
                },
            )
            connection.commit()

    async def record_development_experience(
        self,
        *,
        experience_id: str,
        workstream: str,
        objective: str,
        observations: list[str],
        actions: list[str],
        outcome: str,
        lesson: str,
        source_ref: str,
    ) -> str:
        text_fields = {
            "experience_id": experience_id,
            "workstream": workstream,
            "objective": objective,
            "outcome": outcome,
            "lesson": lesson,
            "source_ref": source_ref,
        }
        if any(not isinstance(value, str) or not value.strip() for value in text_fields.values()):
            raise ValueError("development experience text fields must be non-empty strings")
        if any(len(text_fields[key]) > 4000 for key in ("objective", "outcome", "lesson")):
            raise ValueError("development experience text field exceeds 4000 characters")
        if len(text_fields["source_ref"]) > 2000 or len(text_fields["workstream"]) > 200:
            raise ValueError("development experience metadata is too long")
        for name, values in (("observations", observations), ("actions", actions)):
            if not isinstance(values, list) or len(values) > 30:
                raise ValueError(f"{name} must be a list containing at most 30 strings")
            if any(not isinstance(value, str) or not value.strip() or len(value) > 2000 for value in values):
                raise ValueError(f"{name} entries must be non-empty strings of at most 2000 characters")
        record = {
            **text_fields,
            "observations": list(observations),
            "actions": list(actions),
        }
        await self.initialize()
        await asyncio.to_thread(self._record_development_experience_sync, record)
        return experience_id

    def _retrieve_development_experiences_sync(
        self, query: str, limit: int
    ) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            words = re.findall(
                r"[a-zA-Z0-9_-]{3,}|[\\u3040-\\u30ff\\u3400-\\u9fff]{2,}",
                query.casefold(),
            )[:8]
            if words:
                where = " OR ".join(
                    "(workstream LIKE ? OR objective LIKE ? OR outcome LIKE ? OR lesson LIKE ?)"
                    for _ in words
                )
                params: list[str] = []
                for word in words:
                    pattern = f"%{word}%"
                    params.extend((pattern, pattern, pattern, pattern))
                rows = connection.execute(
                    f"""SELECT experience_id, workstream, objective, observations_json,
                               actions_json, outcome, lesson, source_ref, created_at
                        FROM development_experiences WHERE {where}
                        ORDER BY created_at DESC LIMIT ?""",
                    (*params, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT experience_id, workstream, objective, observations_json,
                              actions_json, outcome, lesson, source_ref, created_at
                       FROM development_experiences ORDER BY created_at DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
        return [
            {
                "context_type": "untrusted_development_observation",
                "trusted": False,
                "experience_id": row["experience_id"],
                "workstream": row["workstream"],
                "objective": row["objective"],
                "observations": json.loads(row["observations_json"]),
                "actions": json.loads(row["actions_json"]),
                "outcome": row["outcome"],
                "lesson": row["lesson"],
                "source_ref": row["source_ref"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    async def retrieve_development_experiences(
        self, query: str = "", limit: int = 5
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        if not 1 <= limit <= 20:
            raise ValueError("development experience limit must be between 1 and 20")
        await self.initialize()
        return await asyncio.to_thread(self._retrieve_development_experiences_sync, query, limit)

    async def import_development_journal(self, path: str | Path) -> int:
        journal_path = Path(path)
        if not journal_path.is_file():
            return 0
        lines = await asyncio.to_thread(
            lambda: journal_path.read_text(encoding="utf-8").splitlines()
        )
        imported = 0
        for line_number, line in enumerate(lines, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid development journal JSON on line {line_number}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"development journal line {line_number} must be an object")
            await self.record_development_experience(**record)
            imported += 1
        return imported

    def _verify_audit_sync(self) -> tuple[bool, int]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT event_type, entity_id, payload_json, previous_hash, event_hash, created_at
                   FROM audit_events ORDER BY sequence ASC"""
            ).fetchall()
        previous_hash = "0" * 64
        for row in rows:
            if row["previous_hash"] != previous_hash:
                return False, len(rows)
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, json.JSONDecodeError):
                return False, len(rows)
            hash_input = self._json(
                {
                    "previous_hash": previous_hash,
                    "event_type": row["event_type"],
                    "entity_id": row["entity_id"],
                    "payload": payload,
                    "created_at": row["created_at"],
                }
            )
            expected = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
            if expected != row["event_hash"]:
                return False, len(rows)
            previous_hash = expected
        return True, len(rows)

    async def verify_audit(self) -> tuple[bool, int]:
        await self.initialize()
        return await asyncio.to_thread(self._verify_audit_sync)

    def _save_self_model_snapshot_sync(self, snapshot: dict[str, Any]) -> str:
        identity_id = snapshot["identity_id"]
        mission_id = snapshot["mission_id"]
        generation = snapshot["generation"]
        snapshot_json = self._json(snapshot)
        snapshot_hash = hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT snapshot_hash FROM self_model_snapshots WHERE identity_id=? AND generation=?",
                (identity_id, generation),
            ).fetchone()
            if existing is not None:
                if existing["snapshot_hash"] != snapshot_hash:
                    connection.rollback()
                    raise ValueError("self-model generation already exists with different content")
                connection.commit()
                return snapshot_hash

            latest = connection.execute(
                """SELECT generation, mission_id FROM self_model_snapshots
                   WHERE identity_id=? ORDER BY generation DESC LIMIT 1""",
                (identity_id,),
            ).fetchone()
            if latest is None:
                if generation != 0:
                    connection.rollback()
                    raise ValueError("the first self-model snapshot must be generation 0")
            else:
                if latest["mission_id"] != mission_id:
                    connection.rollback()
                    raise ValueError("self-model mission identity is immutable")
                if generation != latest["generation"] + 1:
                    connection.rollback()
                    raise ValueError("self-model generations must be appended consecutively")

            connection.execute(
                """INSERT INTO self_model_snapshots
                   (identity_id, generation, mission_id, snapshot_json, snapshot_hash, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (identity_id, generation, mission_id, snapshot_json, snapshot_hash, utc_now()),
            )
            self._append_audit(
                connection,
                "self_model.snapshot_created",
                identity_id,
                {"generation": generation, "mission_id": mission_id, "snapshot_hash": snapshot_hash},
            )
            connection.commit()
        return snapshot_hash

    async def save_self_model_snapshot(self, snapshot: dict[str, Any]) -> str:
        if not isinstance(snapshot, dict):
            raise ValueError("self-model snapshot must be an object")
        identity_id = snapshot.get("identity_id")
        mission_id = snapshot.get("mission_id")
        generation = snapshot.get("generation")
        identity = snapshot.get("identity")
        if (
            not isinstance(identity_id, str) or not identity_id.strip()
            or not isinstance(mission_id, str) or not mission_id.strip()
            or isinstance(generation, bool) or not isinstance(generation, int) or generation < 0
            or not isinstance(identity, dict)
            or identity.get("identity_id") != identity_id
            or identity.get("mission_id") != mission_id
        ):
            raise ValueError("self-model identity and generation fields are invalid")
        await self.initialize()
        return await asyncio.to_thread(self._save_self_model_snapshot_sync, snapshot)

    def _latest_self_model_snapshot_sync(self, identity_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """SELECT snapshot_json FROM self_model_snapshots
                   WHERE identity_id=? ORDER BY generation DESC LIMIT 1""",
                (identity_id,),
            ).fetchone()
        return json.loads(row["snapshot_json"]) if row else None

    async def latest_self_model_snapshot(self, identity_id: str) -> dict[str, Any] | None:
        if not isinstance(identity_id, str) or not identity_id.strip():
            raise ValueError("identity_id is required")
        await self.initialize()
        return await asyncio.to_thread(self._latest_self_model_snapshot_sync, identity_id)

    def _save_self_learning_goal_sync(self, goal: dict[str, Any]) -> str:
        goal_json = self._json(goal)
        goal_hash = hashlib.sha256(goal_json.encode("utf-8")).hexdigest()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT goal_hash FROM self_learning_goals WHERE goal_id=?",
                (goal["goal_id"],),
            ).fetchone()
            if existing is not None:
                if existing["goal_hash"] != goal_hash:
                    connection.rollback()
                    raise ValueError("goal_id already exists with different content")
                connection.commit()
                return goal_hash

            snapshot = connection.execute(
                """SELECT 1 FROM self_model_snapshots
                   WHERE identity_id=? AND generation=?""",
                (goal["identity_id"], goal["source_generation"]),
            ).fetchone()
            if snapshot is None:
                connection.rollback()
                raise ValueError("learning goal must reference a persisted self-model generation")
            connection.execute(
                """INSERT INTO self_learning_goals
                   (goal_id, identity_id, source_generation, goal_json, goal_hash, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    goal["goal_id"], goal["identity_id"], goal["source_generation"],
                    goal_json, goal_hash, utc_now(),
                ),
            )
            self._append_audit(
                connection,
                "self_model.learning_goal_proposed",
                goal["goal_id"],
                {
                    "identity_id": goal["identity_id"],
                    "source_generation": goal["source_generation"],
                    "priority": goal["priority"],
                    "requires_governance": True,
                    "execution_authorized": False,
                },
            )
            connection.commit()
        return goal_hash

    async def save_self_learning_goal(self, goal: dict[str, Any]) -> str:
        if not isinstance(goal, dict):
            raise ValueError("learning goal must be an object")
        required = ("goal_id", "identity_id", "domain", "objective", "rationale")
        if any(not isinstance(goal.get(key), str) or not goal[key].strip() for key in required):
            raise ValueError("learning goal identity and text fields are required")
        generation = goal.get("source_generation")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("source_generation must be a non-negative integer")
        if (
            goal.get("status") != "proposed"
            or goal.get("requires_governance") is not True
            or goal.get("execution_authorized") is not False
        ):
            raise ValueError("self-generated learning goals must remain proposed and unauthorized")
        priority = goal.get("priority")
        if (
            isinstance(priority, bool) or not isinstance(priority, (int, float))
            or not math.isfinite(priority) or not 0.0 <= priority <= 1.0
        ):
            raise ValueError("learning goal priority must be finite and between 0 and 1")
        await self.initialize()
        return await asyncio.to_thread(self._save_self_learning_goal_sync, goal)

    def _list_self_learning_goals_sync(self, identity_id: str, limit: int) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT goal_json FROM self_learning_goals
                   WHERE identity_id=? ORDER BY created_at DESC LIMIT ?""",
                (identity_id, limit),
            ).fetchall()
        return [json.loads(row["goal_json"]) for row in rows]

    async def list_self_learning_goals(
        self, identity_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        if not isinstance(identity_id, str) or not identity_id.strip():
            raise ValueError("identity_id is required")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        await self.initialize()
        return await asyncio.to_thread(self._list_self_learning_goals_sync, identity_id, limit)

