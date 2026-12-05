"""Durable, budgeted, governance-gated autonomous learning task orchestration."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class LearningTask:
    task_id: str
    goal_id: str
    domain: str
    objective: str
    payload: Mapping[str, Any]
    max_attempts: int = 1
    budget_units: float = 10.0
    timeout_seconds: float = 60.0
    status: str = "proposed"
    authorization_ref: str = ""
    created_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        for name in ("task_id","goal_id","domain","objective"):
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():
                raise ValueError(f"{name} is required")
        if not isinstance(self.payload,Mapping):
            raise ValueError("payload must be a mapping")
        json.dumps(dict(self.payload),ensure_ascii=False,allow_nan=False)
        if isinstance(self.max_attempts,bool) or not isinstance(self.max_attempts,int) or not 1<=self.max_attempts<=3:
            raise ValueError("max_attempts must be between 1 and 3")
        if isinstance(self.budget_units,bool) or not isinstance(self.budget_units,(int,float)) or self.budget_units<=0:
            raise ValueError("budget_units must be positive")
        if isinstance(self.timeout_seconds,bool) or not isinstance(self.timeout_seconds,(int,float)) or not 0<self.timeout_seconds<=900:
            raise ValueError("timeout_seconds must be in (0, 900]")
        if self.status not in {"proposed","approved","running","completed","failed","rejected","cancelled"}:
            raise ValueError("invalid learning-task status")


class LearningTaskExecutor(Protocol):
    async def execute(self, task: Mapping[str,Any]) -> Mapping[str,Any]:
        """Execute one bounded task using trusted, explicitly configured capabilities."""


class BoundedLearningOrchestrator:
    """A durable queue that cannot execute a proposal without P.U.C.M. authorization."""

    def __init__(self,database_path:str|Path)->None:
        self.database_path=str(database_path)
        self._is_memory=self.database_path==":memory:"
        self._connect_target=(
            f"file:pecp-autonomy-{uuid4().hex}?mode=memory&cache=shared"
            if self._is_memory else self.database_path
        )
        self._memory_keeper=(
            sqlite3.connect(self._connect_target,uri=True,timeout=15)
            if self._is_memory else None
        )
        if self.database_path!=":memory:":Path(self.database_path).parent.mkdir(parents=True,exist_ok=True)
        self._run_lock=asyncio.Lock()
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS learning_tasks(
                    task_id TEXT PRIMARY KEY, goal_id TEXT NOT NULL, domain TEXT NOT NULL,
                    objective TEXT NOT NULL, payload_json TEXT NOT NULL, max_attempts INTEGER NOT NULL,
                    budget_units REAL NOT NULL, timeout_seconds REAL NOT NULL, status TEXT NOT NULL,
                    authorization_ref TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_learning_tasks_status_created ON learning_tasks(status,created_at);
                CREATE TABLE IF NOT EXISTS learning_task_events(
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
                    event_type TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)

    def _connect(self):
        db=sqlite3.connect(self._connect_target,uri=self._is_memory,timeout=15,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    def propose(self,task:LearningTask)->None:
        if not isinstance(task,LearningTask) or task.status!="proposed" or task.authorization_ref:
            raise ValueError("new learning task must be an unauthorized proposal")
        payload=json.dumps(dict(task.payload),ensure_ascii=False,sort_keys=True,allow_nan=False)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT * FROM learning_tasks WHERE task_id=?",(task.task_id,)).fetchone()
            expected=(task.goal_id,task.domain,task.objective,payload,task.max_attempts,float(task.budget_units),float(task.timeout_seconds))
            if old:
                actual=(old["goal_id"],old["domain"],old["objective"],old["payload_json"],old["max_attempts"],old["budget_units"],old["timeout_seconds"])
                db.rollback()
                if actual!=expected:raise ValueError("task_id already exists with different content")
                return
            db.execute("""INSERT INTO learning_tasks(
                task_id,goal_id,domain,objective,payload_json,max_attempts,budget_units,
                timeout_seconds,status,authorization_ref,attempts,result_json,error,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,'',0,NULL,NULL,?,?)""",
                (task.task_id,task.goal_id,task.domain,task.objective,payload,task.max_attempts,
                 float(task.budget_units),float(task.timeout_seconds),"proposed",_now(),_now()))
            self._event(db,task.task_id,"task.proposed",{"requires_governance":True,"execution_authorized":False})
            db.commit()

    @staticmethod
    def _event(db,task_id,event_type,payload):
        db.execute("INSERT INTO learning_task_events(task_id,event_type,payload_json,created_at) VALUES(?,?,?,?)",
                   (task_id,event_type,json.dumps(payload,ensure_ascii=False,sort_keys=True),_now()))

    def authorize(self,task_id:str,*,decision_status:str,authorization_ref:str)->None:
        if decision_status!="approved" or not isinstance(authorization_ref,str) or not authorization_ref.strip():
            raise ValueError("only an approved P.U.C.M. decision with a receipt can authorize execution")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            cursor=db.execute("""UPDATE learning_tasks SET status='approved',authorization_ref=?,updated_at=?
                WHERE task_id=? AND status='proposed'""",(authorization_ref,_now(),task_id))
            if cursor.rowcount!=1:
                db.rollback();raise ValueError("proposed learning task not found")
            self._event(db,task_id,"task.authorized",{"authorization_ref":authorization_ref,"decision_status":decision_status})
            db.commit()

    def reject(self,task_id:str,*,authorization_ref:str,reason:str)->None:
        if not authorization_ref.strip() or not reason.strip():raise ValueError("rejection needs receipt and reason")
        with closing(self._connect()) as db:
            cursor=db.execute("""UPDATE learning_tasks SET status='rejected',error=?,updated_at=?
                WHERE task_id=? AND status='proposed'""",(reason,_now(),task_id))
            if cursor.rowcount!=1:raise ValueError("proposed learning task not found")
            self._event(db,task_id,"task.rejected",{"authorization_ref":authorization_ref,"reason":reason})

    async def run_next(self,executor:LearningTaskExecutor)->dict[str,Any]|None:
        if not hasattr(executor,"execute"):raise ValueError("executor must implement execute(task)")
        async with self._run_lock:
            with closing(self._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                row=db.execute("""SELECT * FROM learning_tasks WHERE status='approved'
                    AND attempts<max_attempts ORDER BY created_at,task_id LIMIT 1""").fetchone()
                if row is None:
                    db.commit();return None
                if not row["authorization_ref"]:
                    db.rollback();raise RuntimeError("authorized task missing governance receipt")
                attempts=row["attempts"]+1
                db.execute("""UPDATE learning_tasks SET status='running',attempts=?,updated_at=?
                    WHERE task_id=? AND status='approved'""",(attempts,_now(),row["task_id"]))
                self._event(db,row["task_id"],"task.started",{"attempt":attempts,"budget_units":row["budget_units"]})
                db.commit()
            task={
                "task_id":row["task_id"],"goal_id":row["goal_id"],"domain":row["domain"],
                "objective":row["objective"],"payload":json.loads(row["payload_json"]),
                "attempt":attempts,"budget_units":row["budget_units"],
                "authorization_ref":row["authorization_ref"],
            }
            started=time.monotonic()
            error=""
            try:
                result=await asyncio.wait_for(executor.execute(task),timeout=row["timeout_seconds"])
                if not isinstance(result,Mapping):raise ValueError("executor result must be a mapping")
                result=dict(result)
                json.dumps(result,ensure_ascii=False,allow_nan=False)
                cost=result.get("cost_units",0.0)
                if isinstance(cost,bool) or not isinstance(cost,(int,float)) or cost<0:
                    raise ValueError("executor cost_units must be non-negative")
                if cost>row["budget_units"]:
                    raise ValueError("learning task exceeded its authorized budget")
                completed=result.get("success") is True
                final_status="completed" if completed else "failed"
            except asyncio.TimeoutError:
                result={"success":False,"error":"task_timeout"}
                final_status="failed";error="task_timeout"
            except asyncio.CancelledError:
                result={"success":False,"error":"task_cancelled"}
                final_status="cancelled";error="task_cancelled"
                with closing(self._connect()) as db:
                    db.execute("UPDATE learning_tasks SET status=?,result_json=?,error=?,updated_at=? WHERE task_id=? AND status='running'",
                               (final_status,json.dumps(result),error,_now(),row["task_id"]))
                    self._event(db,row["task_id"],"task.cancelled",{"attempt":attempts})
                raise
            except Exception as exc:
                result={"success":False,"error_type":type(exc).__name__,"error":str(exc)[:300]}
                final_status="failed";error=str(exc)[:300]
            elapsed=time.monotonic()-started
            result["duration_seconds"]=round(elapsed,6)
            with closing(self._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""UPDATE learning_tasks SET status=?,result_json=?,error=?,updated_at=?
                    WHERE task_id=? AND status='running'""",
                    (final_status,json.dumps(result,ensure_ascii=False,sort_keys=True),error,_now(),row["task_id"]))
                self._event(db,row["task_id"],"task."+final_status,{"attempt":attempts,"result":result})
                db.commit()
            return {"task_id":row["task_id"],"status":final_status,"attempt":attempts,"result":result}

    def retry(self,task_id:str,*,decision_status:str,authorization_ref:str)->None:
        if decision_status!="approved" or not authorization_ref.strip():
            raise ValueError("retry requires a new approved governance decision")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT attempts,max_attempts,status FROM learning_tasks WHERE task_id=?",(task_id,)).fetchone()
            if row is None or row["status"]!="failed" or row["attempts"]>=row["max_attempts"]:
                db.rollback();raise ValueError("task is not retryable or attempt limit reached")
            db.execute("UPDATE learning_tasks SET status='approved',authorization_ref=?,error=NULL,updated_at=? WHERE task_id=?",
                       (authorization_ref,_now(),task_id))
            self._event(db,task_id,"task.retry_authorized",{"authorization_ref":authorization_ref})
            db.commit()

    def cancel(self,task_id:str,*,authorization_ref:str)->None:
        if not authorization_ref.strip():raise ValueError("cancellation requires authorization reference")
        with closing(self._connect()) as db:
            cursor=db.execute("""UPDATE learning_tasks SET status='cancelled',updated_at=?
                WHERE task_id=? AND status IN ('proposed','approved')""",(_now(),task_id))
            if cursor.rowcount!=1:raise ValueError("only proposed or approved tasks can be cancelled")
            self._event(db,task_id,"task.cancelled",{"authorization_ref":authorization_ref})

    def get(self,task_id:str)->dict[str,Any]|None:
        with closing(self._connect()) as db:
            row=db.execute("SELECT * FROM learning_tasks WHERE task_id=?",(task_id,)).fetchone()
            if row is None:return None
            result=dict(row)
            result["payload"]=json.loads(result.pop("payload_json"))
            result["result"]=json.loads(result.pop("result_json")) if result["result_json"] else None
            result.pop("result_json")
            return result

    def events(self,task_id:str)->list[dict[str,Any]]:
        with closing(self._connect()) as db:
            rows=db.execute("SELECT * FROM learning_task_events WHERE task_id=? ORDER BY event_id",(task_id,)).fetchall()
        return [dict(row)|{"payload":json.loads(row["payload_json"])} for row in rows]
