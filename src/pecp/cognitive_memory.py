"""Persistent cognitive memory and safe procedural-skill execution for PECP.

Episodic events, semantic claims, procedures, and prospective intentions are
separate memory classes. Stored content never becomes trusted merely because it
was remembered. Procedures use a closed, side-effect-free instruction set.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    occurred_at: str
    narrative: str
    context: Mapping[str, Any]
    outcome: str
    source_ref: str
    confidence: float = 0.5
    trust: str = "untrusted"

    def __post_init__(self) -> None:
        for name in ("episode_id", "occurred_at", "narrative", "outcome", "source_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        if not isinstance(self.context, Mapping):
            raise ValueError("episode context must be a mapping")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.trust not in {"untrusted", "reviewed", "approved"}:
            raise ValueError("invalid episode trust level")
        _json(dict(self.context))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"context": dict(self.context)}


@dataclass(frozen=True)
class SemanticFact:
    fact_id: str
    subject: str
    predicate: str
    object_value: Any
    source_ref: str
    confidence: float
    status: str = "candidate"
    created_at: str = field(default_factory=_now)
    supersedes: str | None = None

    def __post_init__(self) -> None:
        for name in ("fact_id", "subject", "predicate", "source_ref"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.status not in {"candidate", "active", "superseded", "revoked"}:
            raise ValueError("invalid semantic fact status")
        _json(self.object_value)


@dataclass(frozen=True)
class SkillStep:
    op: str
    args: Mapping[str, Any] = field(default_factory=dict)

    ALLOWED = frozenset({"recall_episode", "read_context", "compare_values", "check_present", "format_result"})

    def __post_init__(self) -> None:
        if self.op not in self.ALLOWED:
            raise ValueError(f"unsupported skill operation: {self.op}")
        if not isinstance(self.args, Mapping):
            raise ValueError("skill step args must be a mapping")
        _json(dict(self.args))


@dataclass(frozen=True)
class ProceduralSkill:
    skill_id: str
    name: str
    description: str
    domain: str
    steps: tuple[SkillStep, ...]
    source_refs: tuple[str, ...]
    status: str = "candidate"
    version: int = 1

    def __post_init__(self) -> None:
        for name in ("skill_id", "name", "description", "domain"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        if not 1 <= len(self.steps) <= 32 or any(not isinstance(x, SkillStep) for x in self.steps):
            raise ValueError("a skill needs 1-32 validated steps")
        if not self.source_refs or any(not isinstance(x, str) or not x.strip() for x in self.source_refs):
            raise ValueError("skills require provenance references")
        if self.status not in {"candidate", "approved", "retired"}:
            raise ValueError("invalid skill status")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("skill version must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id, "name": self.name, "description": self.description,
            "domain": self.domain, "steps": [{"op": s.op, "args": dict(s.args)} for s in self.steps],
            "source_refs": list(self.source_refs), "status": self.status, "version": self.version,
        }


@dataclass(frozen=True)
class ProspectiveIntention:
    intention_id: str
    objective: str
    due_at: str
    source_ref: str
    status: str = "proposed"
    authorization_ref: str = ""

    def __post_init__(self) -> None:
        for name in ("intention_id", "objective", "due_at", "source_ref"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        if self.status not in {"proposed", "approved", "completed", "cancelled"}:
            raise ValueError("invalid prospective intention status")
        if self.status == "approved" and not self.authorization_ref.strip():
            raise ValueError("approved intention requires governance authorization")


class CognitiveMemoryStore:
    """SQLite-backed episodic, semantic, procedural, and prospective memory."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        if self.database_path != ":memory:":
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
        return connection

    def initialize(self) -> None:
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes(
                    episode_id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL,
                    narrative TEXT NOT NULL, context_json TEXT NOT NULL,
                    outcome TEXT NOT NULL, source_ref TEXT NOT NULL,
                    confidence REAL NOT NULL, trust TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_episode_time ON episodes(occurred_at);
                CREATE TABLE IF NOT EXISTS semantic_facts(
                    fact_id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL,
                    object_json TEXT NOT NULL, source_ref TEXT NOT NULL, confidence REAL NOT NULL,
                    status TEXT NOT NULL, created_at TEXT NOT NULL, supersedes TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_semantic_lookup ON semantic_facts(subject,predicate,status);
                CREATE TABLE IF NOT EXISTS skills(
                    skill_id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL,
                    payload_json TEXT NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS skill_runs(
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT, skill_id TEXT NOT NULL,
                    success INTEGER NOT NULL, result_json TEXT NOT NULL, duration_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS intentions(
                    intention_id TEXT PRIMARY KEY, objective TEXT NOT NULL, due_at TEXT NOT NULL,
                    source_ref TEXT NOT NULL, status TEXT NOT NULL, authorization_ref TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
            """)

    def add_episode(self, episode: Episode) -> bool:
        if not isinstance(episode, Episode):
            raise ValueError("episode must be an Episode")
        payload = episode.to_dict()
        with closing(self._connect()) as db:
            old = db.execute("SELECT * FROM episodes WHERE episode_id=?", (episode.episode_id,)).fetchone()
            if old:
                stored = {
                    "episode_id": old["episode_id"], "occurred_at": old["occurred_at"],
                    "narrative": old["narrative"], "context": json.loads(old["context_json"]),
                    "outcome": old["outcome"], "source_ref": old["source_ref"],
                    "confidence": old["confidence"], "trust": old["trust"],
                }
                if stored != payload:
                    raise ValueError("episode_id already exists with different content")
                return False
            db.execute(
                """INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?)""",
                (episode.episode_id, episode.occurred_at, episode.narrative, _json(dict(episode.context)),
                 episode.outcome, episode.source_ref, float(episode.confidence), episode.trust, _now()),
            )
        return True

    def search_episodes(self, query: str = "", *, limit: int = 20, include_untrusted: bool = True) -> list[dict[str, Any]]:
        if not isinstance(query, str) or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("invalid episode query or limit")
        clauses, params = [], []
        if query:
            clauses.append("(narrative LIKE ? OR outcome LIKE ? OR context_json LIKE ?)")
            pattern = "%" + query.replace("%", "\\%").replace("_", "\\_") + "%"
            params.extend([pattern, pattern, pattern])
        if not include_untrusted:
            clauses.append("trust='approved'")
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT * FROM episodes{where} ORDER BY occurred_at DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [
            {"episode_id": row["episode_id"], "occurred_at": row["occurred_at"],
             "narrative": row["narrative"], "context": json.loads(row["context_json"]),
             "outcome": row["outcome"], "source_ref": row["source_ref"],
             "confidence": row["confidence"], "trust": row["trust"]}
            for row in rows
        ]

    def add_semantic_fact(self, fact: SemanticFact) -> dict[str, Any]:
        if not isinstance(fact, SemanticFact):
            raise ValueError("fact must be a SemanticFact")
        object_json = _json(fact.object_value)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT object_json,source_ref,confidence,status FROM semantic_facts WHERE fact_id=?", (fact.fact_id,)).fetchone()
            if old:
                if (old["object_json"],old["source_ref"],old["confidence"],old["status"]) != (object_json,fact.source_ref,float(fact.confidence),fact.status):
                    db.rollback()
                    raise ValueError("fact_id already exists with different content")
                db.commit()
                return {"inserted": False, "requires_review": fact.status == "candidate", "conflicts": []}
            active = db.execute(
                """SELECT fact_id, object_json FROM semantic_facts
                   WHERE subject=? AND predicate=? AND status='active'""",
                (fact.subject, fact.predicate),
            ).fetchall()
            conflicts = [row["fact_id"] for row in active if row["object_json"] != object_json]
            if conflicts and fact.status == "active":
                db.rollback()
                raise ValueError("conflicting facts require review before activation")
            db.execute("INSERT INTO semantic_facts VALUES(?,?,?,?,?,?,?,?,?)", (
                fact.fact_id, fact.subject, fact.predicate, object_json, fact.source_ref,
                float(fact.confidence), "candidate" if conflicts else fact.status,
                fact.created_at, fact.supersedes,
            ))
            db.commit()
        return {"inserted": True, "requires_review": bool(conflicts) or fact.status == "candidate", "conflicts": conflicts}

    def promote_semantic_fact(self, fact_id: str, *, authorization_ref: str) -> None:
        if not isinstance(authorization_ref, str) or not authorization_ref.strip():
            raise ValueError("promotion requires a governance authorization reference")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            candidate = db.execute("SELECT * FROM semantic_facts WHERE fact_id=?", (fact_id,)).fetchone()
            if candidate is None or candidate["status"] != "candidate":
                db.rollback()
                raise ValueError("only a candidate semantic fact can be promoted")
            db.execute(
                """UPDATE semantic_facts SET status='superseded'
                   WHERE subject=? AND predicate=? AND status='active'""",
                (candidate["subject"], candidate["predicate"]),
            )
            db.execute("UPDATE semantic_facts SET status='active' WHERE fact_id=?", (fact_id,))
            db.commit()

    def revoke_semantic_fact(self, fact_id: str, *, authorization_ref: str) -> None:
        if not authorization_ref.strip():
            raise ValueError("revocation requires an authorization reference")
        with closing(self._connect()) as db:
            cursor = db.execute("UPDATE semantic_facts SET status='revoked' WHERE fact_id=? AND status='active'", (fact_id,))
            if cursor.rowcount != 1:
                raise ValueError("active semantic fact not found")

    def query_semantic_facts(self, subject: str = "", predicate: str = "", *, include_candidates: bool = False, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        clauses, params = ["status IN ('active','candidate')" if include_candidates else "status='active'"], []
        if subject:
            clauses.append("subject=?"); params.append(subject)
        if predicate:
            clauses.append("predicate=?"); params.append(predicate)
        with closing(self._connect()) as db:
            rows=db.execute("SELECT * FROM semantic_facts WHERE "+" AND ".join(clauses)+" ORDER BY created_at DESC LIMIT ?",(*params,limit)).fetchall()
        return [{"fact_id":r["fact_id"],"subject":r["subject"],"predicate":r["predicate"],
                 "object_value":json.loads(r["object_json"]),"source_ref":r["source_ref"],
                 "confidence":r["confidence"],"status":r["status"],"supersedes":r["supersedes"]}
                for r in rows]

    def add_skill(self, skill: ProceduralSkill, *, authorization_ref: str = "") -> None:
        if not isinstance(skill, ProceduralSkill):
            raise ValueError("skill must be a ProceduralSkill")
        if skill.status == "approved" and not authorization_ref.strip():
            raise ValueError("approved skill requires governance authorization")
        payload = _json(skill.to_dict())
        with closing(self._connect()) as db:
            old=db.execute("SELECT payload_json FROM skills WHERE skill_id=?",(skill.skill_id,)).fetchone()
            if old and old["payload_json"] != payload:
                raise ValueError("skill_id already exists with different content")
            if old:
                return
            db.execute("INSERT INTO skills VALUES(?,?,?,?,?,?,?)",(
                skill.skill_id,skill.name,skill.domain,payload,skill.version,skill.status,_now()
            ))

    def execute_skill(self, skill_id: str, context: Mapping[str, Any], *, max_steps: int = 32) -> dict[str, Any]:
        if not isinstance(context, Mapping):
            raise ValueError("skill context must be a mapping")
        if isinstance(max_steps,bool) or not isinstance(max_steps,int) or not 1<=max_steps<=32:
            raise ValueError("max_steps must be between 1 and 32")
        with closing(self._connect()) as db:
            row=db.execute("SELECT payload_json,status FROM skills WHERE skill_id=?",(skill_id,)).fetchone()
        if row is None or row["status"] != "approved":
            raise ValueError("skill is absent or not governance-approved")
        skill=json.loads(row["payload_json"])
        steps=skill["steps"]
        if len(steps)>max_steps:
            raise ValueError("skill exceeds execution step budget")
        started=time.perf_counter()
        variables: dict[str,Any]=dict(context)
        trace=[]
        success=False
        try:
            for step in steps:
                op,args=step["op"],step["args"]
                if op=="recall_episode":
                    variables[args["output"]]=self.search_episodes(str(args.get("query","")),limit=min(int(args.get("limit",5)),20))
                elif op=="read_context":
                    variables[args["output"]]=variables.get(args["key"])
                elif op=="compare_values":
                    variables[args["output"]]=(variables.get(args["left"])==variables.get(args["right"]))
                elif op=="check_present":
                    variables[args["output"]]=bool(variables.get(args["key"]))
                elif op=="format_result":
                    variables[args["output"]]=str(args.get("template","")).format_map(
                        {key:str(value) for key,value in variables.items()}
                    )
                trace.append({"op":op,"output_keys":[key for key in variables if key not in context]})
            success=True
            result={"success":True,"result":variables,"trace":trace,"effects":"memory-only"}
        except Exception as error:
            result={"success":False,"error_type":type(error).__name__,"error":str(error)[:300],"trace":trace}
        elapsed=(time.perf_counter()-started)*1000
        with closing(self._connect()) as db:
            db.execute("INSERT INTO skill_runs(skill_id,success,result_json,duration_ms,created_at) VALUES(?,?,?,?,?)",
                       (skill_id,int(success),_json(result),elapsed,_now()))
        return result

    def schedule_intention(self, intention: ProspectiveIntention) -> None:
        if intention.status != "proposed":
            raise ValueError("new prospective intentions must start proposed")
        with closing(self._connect()) as db:
            old=db.execute("SELECT objective,due_at,source_ref FROM intentions WHERE intention_id=?",(intention.intention_id,)).fetchone()
            expected=(intention.objective,intention.due_at,intention.source_ref)
            if old:
                if (old["objective"],old["due_at"],old["source_ref"])!=expected:
                    raise ValueError("intention ID already exists with different content")
                return
            db.execute("INSERT INTO intentions VALUES(?,?,?,?,?,?,?,?)",(
                intention.intention_id,intention.objective,intention.due_at,intention.source_ref,
                "proposed","",_now(),_now()
            ))

    def authorize_intention(self, intention_id: str, *, decision_status: str, authorization_ref: str) -> None:
        if decision_status != "approved" or not authorization_ref.strip():
            raise ValueError("prospective intention requires approved P.U.C.M. decision and receipt")
        with closing(self._connect()) as db:
            cursor=db.execute(
                "UPDATE intentions SET status='approved',authorization_ref=?,updated_at=? WHERE intention_id=? AND status='proposed'",
                (authorization_ref,_now(),intention_id)
            )
            if cursor.rowcount!=1:
                raise ValueError("proposed intention not found")

    def due_intentions(self, *, now: str | None = None, limit: int = 20) -> list[dict[str,Any]]:
        timestamp=now or _now()
        if not 1<=limit<=100: raise ValueError("limit must be between 1 and 100")
        with closing(self._connect()) as db:
            rows=db.execute(
                """SELECT * FROM intentions WHERE status='approved' AND due_at<=?
                   ORDER BY due_at LIMIT ?""",(timestamp,limit)
            ).fetchall()
        return [dict(r) for r in rows]

    def complete_intention(self, intention_id: str, *, completion_ref: str) -> None:
        if not completion_ref.strip(): raise ValueError("completion evidence is required")
        with closing(self._connect()) as db:
            cursor=db.execute(
                "UPDATE intentions SET status='completed',updated_at=? WHERE intention_id=? AND status='approved'",
                (_now(),intention_id)
            )
            if cursor.rowcount!=1: raise ValueError("approved intention not found")
