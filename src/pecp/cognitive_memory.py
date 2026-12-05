"""Persistent cognitive memory and safe procedural-skill execution for PECP.

Episodic events, semantic claims, procedures, and prospective intentions are
separate memory classes. Stored content never becomes trusted merely because it
was remembered. Procedures use a closed, side-effect-free instruction set.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4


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
        self._is_memory = self.database_path == ":memory:"
        self._connect_target = (
            f"file:pecp-cognitive-{uuid4().hex}?mode=memory&cache=shared"
            if self._is_memory else self.database_path
        )
        self._memory_keeper = (
            sqlite3.connect(self._connect_target, uri=True, timeout=15)
            if self._is_memory else None
        )
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._connect_target, uri=self._is_memory, timeout=15, isolation_level=None
        )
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
                CREATE TABLE IF NOT EXISTS metacognitive_forecasts(
                    forecast_id TEXT PRIMARY KEY, domain TEXT NOT NULL, probability REAL NOT NULL,
                    description TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metacognitive_outcomes(
                    forecast_id TEXT PRIMARY KEY REFERENCES metacognitive_forecasts(forecast_id),
                    occurred INTEGER NOT NULL, evaluator_id TEXT NOT NULL,
                    evidence_ref TEXT NOT NULL, recorded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS social_observations(
                    observation_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_social_agent ON social_observations(agent_id,created_at);
                CREATE TABLE IF NOT EXISTS social_beliefs(
                    hypothesis_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS causal_observations(
                    model_id TEXT NOT NULL, observation_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(model_id,observation_id)
                );
                CREATE TABLE IF NOT EXISTS consciousness_experiments(
                    experiment_id TEXT PRIMARY KEY, hypothesis_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL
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
            clauses.append("(narrative LIKE ? ESCAPE '\\' OR outcome LIKE ? ESCAPE '\\' OR context_json LIKE ? ESCAPE '\\')")
            pattern = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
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

    def query_semantic_facts(
        self, subject: str = "", predicate: str = "", *,
        include_candidates: bool = False, include_history: bool = False, limit: int = 100,
    ) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        status_clause = (
            "status IN ('active','candidate','superseded','revoked')" if include_history
            else "status IN ('active','candidate')" if include_candidates
            else "status='active'"
        )
        clauses, params = [status_clause], []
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

    def authorize_skill(self, skill_id: str, *, authorization_ref: str) -> None:
        if not isinstance(authorization_ref, str) or not authorization_ref.strip():
            raise ValueError("skill approval requires governance authorization")
        with closing(self._connect()) as db:
            row = db.execute("SELECT payload_json,status FROM skills WHERE skill_id=?", (skill_id,)).fetchone()
            if row is None or row["status"] != "candidate":
                raise ValueError("candidate skill not found")
            payload = json.loads(row["payload_json"])
            payload["status"] = "approved"
            db.execute("UPDATE skills SET payload_json=?,status='approved' WHERE skill_id=?",
                       (_json(payload), skill_id))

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

    def induce_skill_from_episodes(
        self, episode_ids: Sequence[str], *, skill_id: str, name: str,
        description: str, domain: str,
    ) -> ProceduralSkill:
        """Induce a candidate procedure from repeated, successful, validated skill traces.

        Only identical sequences in the closed SkillStep DSL can be generalized.
        The result remains a candidate and cannot execute until approved.
        """
        ids=tuple(episode_ids)
        if len(ids)<2 or len(ids)!=len(set(ids)):
            raise ValueError("skill induction requires at least two distinct episodes")
        placeholders=",".join("?" for _ in ids)
        with closing(self._connect()) as db:
            rows=db.execute(
                f"SELECT * FROM episodes WHERE episode_id IN ({placeholders})",
                ids,
            ).fetchall()
        if len(rows)!=len(ids):
            raise ValueError("all source episodes must exist")
        rows_by_id={row["episode_id"]:row for row in rows}
        ordered=[rows_by_id[item] for item in ids]
        if any(row["outcome"] not in {"success","completed","goal_reached"} for row in ordered):
            raise ValueError("skill induction requires successful source episodes")
        step_payloads=[]
        source_refs=[]
        for row in ordered:
            context=json.loads(row["context_json"])
            raw_steps=context.get("skill_steps")
            if not isinstance(raw_steps,list) or not raw_steps:
                raise ValueError("each episode must contain a validated skill_steps trace")
            normalized=[]
            for raw in raw_steps:
                if not isinstance(raw,dict) or set(raw)-{"op","args"} or "op" not in raw:
                    raise ValueError("skill trace contains an invalid step")
                step=SkillStep(op=raw["op"],args=raw.get("args",{}))
                normalized.append({"op":step.op,"args":dict(step.args)})
            step_payloads.append(_json(normalized))
            source_refs.append(row["source_ref"])
        if len(set(step_payloads))!=1:
            raise ValueError("source episodes do not share a repeatable procedure")
        steps_raw=json.loads(step_payloads[0])
        skill=ProceduralSkill(
            skill_id=skill_id,name=name,description=description,domain=domain,
            steps=tuple(SkillStep(op=item["op"],args=item["args"]) for item in steps_raw),
            source_refs=tuple(sorted(set(source_refs))),
            status="candidate",
        )
        self.add_skill(skill)
        return skill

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

    def record_metacognitive_forecast(self, forecast: Mapping[str, Any]) -> None:
        text_fields=("forecast_id","domain","event_description")
        if not isinstance(forecast,Mapping) or any(
            not isinstance(forecast.get(k),str) or not forecast[k].strip()
            for k in text_fields
        ):
            raise ValueError("invalid metacognitive forecast")
        probability=forecast.get("probability")
        if (
            isinstance(probability,bool) or not isinstance(probability,(int,float))
            or not math.isfinite(float(probability)) or not 0<=probability<=1
        ):
            raise ValueError("forecast probability must be between 0 and 1")
        with closing(self._connect()) as db:
            old=db.execute("SELECT * FROM metacognitive_forecasts WHERE forecast_id=?",(forecast["forecast_id"],)).fetchone()
            value=(forecast["domain"],float(probability),forecast["event_description"])
            if old:
                if (old["domain"],old["probability"],old["description"])!=value:
                    raise ValueError("forecast ID already exists with different content")
                return
            db.execute("INSERT INTO metacognitive_forecasts VALUES(?,?,?,?,?)",
                       (forecast["forecast_id"],*value,_now()))

    def record_metacognitive_outcome(self, outcome: Mapping[str, Any]) -> None:
        required=("forecast_id","evaluator_id","evidence_ref")
        if not isinstance(outcome,Mapping) or any(not isinstance(outcome.get(k),str) or not outcome[k].strip() for k in required):
            raise ValueError("invalid metacognitive outcome")
        if type(outcome.get("occurred")) is not bool:
            raise ValueError("outcome occurred must be boolean")
        with closing(self._connect()) as db:
            forecast=db.execute("SELECT 1 FROM metacognitive_forecasts WHERE forecast_id=?",(outcome["forecast_id"],)).fetchone()
            if forecast is None:raise ValueError("outcome must reference an existing forecast")
            old=db.execute("SELECT * FROM metacognitive_outcomes WHERE forecast_id=?",(outcome["forecast_id"],)).fetchone()
            value=(int(outcome["occurred"]),outcome["evaluator_id"],outcome["evidence_ref"])
            if old:
                if (old["occurred"],old["evaluator_id"],old["evidence_ref"])!=value:
                    raise ValueError("metacognitive outcome is immutable")
                return
            db.execute("INSERT INTO metacognitive_outcomes VALUES(?,?,?,?,?)",
                       (outcome["forecast_id"],*value,_now()))

    def metacognitive_calibration_report(self, *, bins: int = 10, domain: str = "") -> dict[str, Any]:
        if isinstance(bins,bool) or not isinstance(bins,int) or not 2<=bins<=20:
            raise ValueError("bins must be between 2 and 20")
        with closing(self._connect()) as db:
            rows=db.execute("""SELECT f.probability,o.occurred FROM metacognitive_forecasts f
                JOIN metacognitive_outcomes o USING(forecast_id) WHERE (?='' OR f.domain=?)""",
                (domain,domain)).fetchall()
        pairs=[(float(r["probability"]),float(r["occurred"])) for r in rows]
        if not pairs:
            return {"sample_count":0,"brier_score":None,"expected_calibration_error":None,
                    "mean_forecast_probability":None,"observed_frequency":None,"bin_count":bins}
        n=len(pairs)
        brier=sum((p-y)**2 for p,y in pairs)/n
        ece=0.0
        for i in range(bins):
            low,high=i/bins,(i+1)/bins
            bucket=[(p,y) for p,y in pairs if low<=p<high or (i==bins-1 and p==1.0)]
            if bucket:
                ece+=len(bucket)/n*abs(sum(p for p,_ in bucket)/len(bucket)-sum(y for _,y in bucket)/len(bucket))
        return {"sample_count":n,"brier_score":round(brier,8),
                "expected_calibration_error":round(ece,8),
                "mean_forecast_probability":round(sum(p for p,_ in pairs)/n,8),
                "observed_frequency":round(sum(y for _,y in pairs)/n,8),"bin_count":bins}

    def record_social_observation(self, observation: Mapping[str, Any]) -> None:
        if not isinstance(observation,Mapping) or not isinstance(observation.get("observation_id"),str) or not observation["observation_id"].strip() or not isinstance(observation.get("agent_id"),str) or not observation["agent_id"].strip():
            raise ValueError("social observation requires observation_id and agent_id")
        payload=_json(dict(observation))
        with closing(self._connect()) as db:
            old=db.execute("SELECT payload_json FROM social_observations WHERE observation_id=?",(observation["observation_id"],)).fetchone()
            if old:
                if old["payload_json"]!=payload:raise ValueError("social observation ID conflict")
                return
            db.execute("INSERT INTO social_observations VALUES(?,?,?,?)",
                       (observation["observation_id"],observation["agent_id"],payload,_now()))

    def record_social_belief(self, belief: Mapping[str, Any]) -> None:
        if not isinstance(belief,Mapping) or not isinstance(belief.get("hypothesis_id"),str) or not isinstance(belief.get("agent_id"),str):
            raise ValueError("social belief requires hypothesis_id and agent_id")
        payload=_json(dict(belief))
        with closing(self._connect()) as db:
            old=db.execute("SELECT payload_json FROM social_beliefs WHERE hypothesis_id=?",(belief["hypothesis_id"],)).fetchone()
            if old:
                if old["payload_json"]!=payload:raise ValueError("social belief ID conflict")
                return
            db.execute("INSERT INTO social_beliefs VALUES(?,?,?,?)",
                       (belief["hypothesis_id"],belief["agent_id"],payload,_now()))

    def social_record(self, agent_id: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            observations=db.execute("SELECT payload_json FROM social_observations WHERE agent_id=? ORDER BY created_at",(agent_id,)).fetchall()
            beliefs=db.execute("SELECT payload_json FROM social_beliefs WHERE agent_id=? ORDER BY created_at",(agent_id,)).fetchall()
        return {"agent_id":agent_id,
                "observations":[json.loads(row["payload_json"]) for row in observations],
                "inferred_beliefs":[json.loads(row["payload_json"]) for row in beliefs],
                "inferences_are_not_observed_facts":True}

    def social_agent_ids(self) -> list[str]:
        with closing(self._connect()) as db:
            rows=db.execute("""SELECT agent_id FROM social_observations
                UNION SELECT agent_id FROM social_beliefs ORDER BY agent_id""").fetchall()
        return [row["agent_id"] for row in rows]

    def record_causal_observation(self, model_id: str, observation: Mapping[str, Any]) -> None:
        if not isinstance(model_id,str) or not model_id.strip() or not isinstance(observation,Mapping):
            raise ValueError("model_id and observation mapping are required")
        observation_id=observation.get("observation_id")
        if not isinstance(observation_id,str) or not observation_id.strip():
            raise ValueError("causal observation requires observation_id")
        payload=_json(dict(observation))
        with closing(self._connect()) as db:
            old=db.execute("SELECT payload_json FROM causal_observations WHERE model_id=? AND observation_id=?",
                           (model_id,observation_id)).fetchone()
            if old:
                if old["payload_json"]!=payload:raise ValueError("causal observation ID conflict")
                return
            db.execute("INSERT INTO causal_observations VALUES(?,?,?,?)",
                       (model_id,observation_id,payload,_now()))

    def causal_observations(self, model_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows=db.execute("SELECT payload_json FROM causal_observations WHERE model_id=? ORDER BY created_at",
                            (model_id,)).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def record_consciousness_experiment(self, report: Mapping[str, Any], *, experiment_id: str) -> None:
        if not isinstance(experiment_id,str) or not experiment_id.strip() or not isinstance(report,Mapping):
            raise ValueError("experiment_id and report are required")
        hypothesis=report.get("hypothesis",{})
        hypothesis_id=hypothesis.get("hypothesis_id") if isinstance(hypothesis,Mapping) else None
        if not isinstance(hypothesis_id,str) or not hypothesis_id.strip():
            raise ValueError("experiment report must identify its hypothesis")
        payload=_json(dict(report))
        with closing(self._connect()) as db:
            old=db.execute("SELECT payload_json FROM consciousness_experiments WHERE experiment_id=?",
                           (experiment_id,)).fetchone()
            if old:
                if old["payload_json"]!=payload:raise ValueError("experiment ID conflict")
                return
            db.execute("INSERT INTO consciousness_experiments VALUES(?,?,?,?)",
                       (experiment_id,hypothesis_id,payload,_now()))

    def consciousness_experiments(self, hypothesis_id: str = "", *, limit: int = 50) -> list[dict[str,Any]]:
        if isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=500:
            raise ValueError("limit must be between 1 and 500")
        with closing(self._connect()) as db:
            rows=db.execute("""SELECT payload_json FROM consciousness_experiments
                WHERE (?='' OR hypothesis_id=?) ORDER BY created_at DESC LIMIT ?""",
                (hypothesis_id,hypothesis_id,limit)).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]
