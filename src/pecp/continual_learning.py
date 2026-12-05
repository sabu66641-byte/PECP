"""Testable parameter-efficient continual learning for PECP's local model backend.

The implementation trains a low-rank residual adapter while keeping the base
linear model frozen. Each update is evaluated on held-out current and prior-task
data; failed retention gates roll the adapter back. This is a working continual
learner for numeric models, not a claim that closed hosted LLM weights can be
modified through their inference APIs.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _vector(value: Sequence[float], name: str) -> tuple[float,...]:
    result=tuple(float(x) for x in value)
    if not result or any(not math.isfinite(x) for x in result):
        raise ValueError(f"{name} must be a non-empty finite vector")
    return result


@dataclass(frozen=True)
class RegressionExample:
    inputs: tuple[float,...]
    targets: tuple[float,...]

    def __post_init__(self) -> None:
        object.__setattr__(self,"inputs",_vector(self.inputs,"inputs"))
        object.__setattr__(self,"targets",_vector(self.targets,"targets"))
        if len(self.inputs)<1 or len(self.targets)<1:
            raise ValueError("inputs and targets cannot be empty")


@dataclass(frozen=True)
class ContinualTask:
    task_id: str
    train: tuple[RegressionExample,...]
    validation: tuple[RegressionExample,...]
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.task_id,str) or not self.task_id.strip():
            raise ValueError("task_id is required")
        if not self.train or not self.validation:
            raise ValueError("train and held-out validation examples are required")
        if any(not isinstance(x,RegressionExample) for x in self.train+self.validation):
            raise ValueError("task examples must be RegressionExample values")


@dataclass
class LowRankAdapter:
    """Delta W = B @ A; the frozen base weights are never modified."""

    a: list[list[float]]
    b: list[list[float]]
    version: int = 0

    def clone(self) -> "LowRankAdapter":
        return LowRankAdapter([row[:] for row in self.a],[row[:] for row in self.b],self.version)

    def to_dict(self) -> dict[str,Any]:
        return {"a":self.a,"b":self.b,"version":self.version}


@dataclass(frozen=True)
class ContinualLearningReport:
    task_id: str
    accepted: bool
    adapter_version_before: int
    adapter_version_after: int
    baseline_validation_mse: float
    candidate_validation_mse: float
    retention_before: dict[str,float]
    retention_after: dict[str,float]
    rollback_reason: str
    epochs: int

    def to_dict(self) -> dict[str,Any]:
        return asdict(self)


class AdapterCheckpointStore:
    """Append-only adapter versions with content hashes and explicit rollback metadata."""

    def __init__(self,database_path: str|Path) -> None:
        self.database_path=str(database_path)
        if self.database_path!=":memory:":
            Path(self.database_path).parent.mkdir(parents=True,exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS adapter_checkpoints(
                version INTEGER PRIMARY KEY, task_id TEXT NOT NULL, payload_json TEXT NOT NULL,
                payload_hash TEXT NOT NULL, accepted_at TEXT NOT NULL, active INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS adapter_events(
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,
                version INTEGER NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL)""")

    def _connect(self):
        db=sqlite3.connect(self.database_path,timeout=15,isolation_level=None)
        db.row_factory=sqlite3.Row
        return db

    def save(self,adapter:LowRankAdapter,task_id:str,*,active:bool=True)->str:
        payload=json.dumps(adapter.to_dict(),sort_keys=True,separators=(",",":"),allow_nan=False)
        digest=hashlib.sha256(payload.encode()).hexdigest()
        with closing(self._connect()) as db:
            old=db.execute("SELECT payload_hash FROM adapter_checkpoints WHERE version=?",(adapter.version,)).fetchone()
            if old and old["payload_hash"]!=digest:
                raise ValueError("adapter version already exists with different content")
            if old is None:
                db.execute("INSERT INTO adapter_checkpoints VALUES(?,?,?,?,?,?)",(
                    adapter.version,task_id,payload,digest,_now(),int(active)))
            if active:
                db.execute("UPDATE adapter_checkpoints SET active=0")
                db.execute("UPDATE adapter_checkpoints SET active=1 WHERE version=?",(adapter.version,))
            db.execute("INSERT INTO adapter_events(event_type,version,payload_json,created_at) VALUES(?,?,?,?)",(
                "adapter.accepted" if active else "adapter.staged",adapter.version,
                json.dumps({"task_id":task_id,"sha256":digest}),_now()))
        return digest

    def latest_active(self)->dict[str,Any]|None:
        with closing(self._connect()) as db:
            row=db.execute("SELECT * FROM adapter_checkpoints WHERE active=1 ORDER BY version DESC LIMIT 1").fetchone()
        if row is None:return None
        payload=json.loads(row["payload_json"])
        payload.update({"task_id":row["task_id"],"sha256":row["payload_hash"]})
        return payload

    def list_versions(self)->list[dict[str,Any]]:
        with closing(self._connect()) as db:
            rows=db.execute("SELECT version,task_id,payload_hash,active,accepted_at FROM adapter_checkpoints ORDER BY version").fetchall()
        return [dict(row) for row in rows]


class LowRankContinualLearner:
    """Offline LoRA-like numeric model with replay, retention evaluation, and rollback."""

    def __init__(
        self,
        *,
        base_weights: Sequence[Sequence[float]],
        rank: int = 2,
        learning_rate: float = 0.01,
        seed: int = 7,
        checkpoint_store: AdapterCheckpointStore | None = None,
    ) -> None:
        weights=tuple(tuple(float(x) for x in row) for row in base_weights)
        if not weights or not weights[0] or any(len(row)!=len(weights[0]) for row in weights):
            raise ValueError("base_weights must be a non-empty rectangular matrix")
        if any(not math.isfinite(x) for row in weights for x in row):
            raise ValueError("base_weights must be finite")
        self.base_weights=weights
        self.output_dim=len(weights)
        self.input_dim=len(weights[0])
        if isinstance(rank,bool) or not isinstance(rank,int) or not 1<=rank<=min(16,self.input_dim*2):
            raise ValueError("rank must be between 1 and min(16, 2*input_dim)")
        if isinstance(learning_rate,bool) or not isinstance(learning_rate,(int,float)) or not math.isfinite(learning_rate) or not 0<learning_rate<=0.1:
            raise ValueError("learning_rate must be in (0, 0.1]")
        self.rank=rank
        self.learning_rate=float(learning_rate)
        rng=random.Random(seed)
        self.adapter=LowRankAdapter(
            a=[[rng.uniform(-0.05,0.05) for _ in range(self.input_dim)] for _ in range(rank)],
            b=[[rng.uniform(-0.05,0.05) for _ in range(rank)] for _ in range(self.output_dim)],
        )
        self.retention_suites:dict[str,tuple[RegressionExample,...]]={}
        self.checkpoint_store=checkpoint_store
        if checkpoint_store:
            persisted=checkpoint_store.latest_active()
            if persisted is None:
                checkpoint_store.save(self.adapter,"initial-base-adapter")
            else:
                self.adapter=LowRankAdapter(
                    [list(row) for row in persisted["a"]],
                    [list(row) for row in persisted["b"]],
                    int(persisted["version"]),
                )

    def predict(self,inputs:Sequence[float])->tuple[float,...]:
        x=_vector(inputs,"inputs")
        if len(x)!=self.input_dim:
            raise ValueError("input dimension mismatch")
        z=[sum(a*xj for a,xj in zip(row,x)) for row in self.adapter.a]
        output=[]
        for i in range(self.output_dim):
            base=sum(self.base_weights[i][j]*x[j] for j in range(self.input_dim))
            delta=sum(self.adapter.b[i][r]*z[r] for r in range(self.rank))
            output.append(base+delta)
        return tuple(output)

    def evaluate(self,examples:Sequence[RegressionExample])->float:
        if not examples:raise ValueError("evaluation examples are required")
        total=0.0; count=0
        for item in examples:
            if len(item.inputs)!=self.input_dim or len(item.targets)!=self.output_dim:
                raise ValueError("example dimensions do not match model")
            pred=self.predict(item.inputs)
            total+=sum((a-b)**2 for a,b in zip(pred,item.targets))
            count+=self.output_dim
        return total/count

    def register_retention_suite(self,task_id:str,examples:Sequence[RegressionExample])->None:
        if not task_id.strip() or not examples:
            raise ValueError("task_id and retention examples are required")
        self.retention_suites[task_id]=tuple(examples)

    def train_task(
        self,
        task:ContinualTask,
        *,
        epochs:int=200,
        replay_weight:float=1.0,
        max_forgetting:float=0.05,
        minimum_gain:float=1e-5,
    )->ContinualLearningReport:
        if not isinstance(task,ContinualTask):raise ValueError("task must be a ContinualTask")
        if isinstance(epochs,bool) or not isinstance(epochs,int) or not 1<=epochs<=5000:
            raise ValueError("epochs must be between 1 and 5000")
        if not 0<=replay_weight<=5 or not 0<=max_forgetting<=1 or not 0<=minimum_gain<1e6:
            raise ValueError("invalid training or acceptance bound")
        all_examples=list(task.train)
        for suite in self.retention_suites.values():
            all_examples.extend(suite)
        if not all_examples:raise ValueError("training data is empty")
        if any(len(x.inputs)!=self.input_dim or len(x.targets)!=self.output_dim for x in all_examples+list(task.validation)):
            raise ValueError("dataset dimensions do not match model")

        before=self.adapter.clone()
        version_before=before.version
        baseline=self.evaluate(task.validation)
        retention_before={name:self.evaluate(items) for name,items in self.retention_suites.items()}
        train_items=[(x,1.0) for x in task.train]
        train_items.extend((x,replay_weight) for suite in self.retention_suites.values() for x in suite)
        train_items=[item for item in train_items if item[1]>0]
        for _ in range(epochs):
            grad_a=[[0.0 for _ in range(self.input_dim)] for _ in range(self.rank)]
            grad_b=[[0.0 for _ in range(self.rank)] for _ in range(self.output_dim)]
            total_weight=sum(weight for _,weight in train_items)
            for example,weight in train_items:
                x=example.inputs
                z=[sum(a*xj for a,xj in zip(row,x)) for row in self.adapter.a]
                prediction=self.predict(x)
                error=[prediction[i]-example.targets[i] for i in range(self.output_dim)]
                for i in range(self.output_dim):
                    for r in range(self.rank):
                        grad_b[i][r]+=weight*2.0*error[i]*z[r]
                for r in range(self.rank):
                    back=sum(2.0*weight*error[i]*self.adapter.b[i][r] for i in range(self.output_dim))
                    for j in range(self.input_dim):
                        grad_a[r][j]+=back*x[j]
            scale=self.learning_rate/max(total_weight,1e-12)
            for r in range(self.rank):
                for j in range(self.input_dim):
                    self.adapter.a[r][j]-=scale*grad_a[r][j]
            for i in range(self.output_dim):
                for r in range(self.rank):
                    self.adapter.b[i][r]-=scale*grad_b[i][r]

        candidate=self.evaluate(task.validation)
        retention_after={name:self.evaluate(items) for name,items in self.retention_suites.items()}
        forgotten=[
            name for name,before_mse in retention_before.items()
            if retention_after[name] > before_mse + max_forgetting
        ]
        accepted=(candidate+minimum_gain<baseline) and not forgotten and all(
            math.isfinite(x) for row in self.adapter.a+self.adapter.b for x in row
        )
        reason=""
        if not accepted:
            reason=("retention_regression:"+",".join(forgotten)) if forgotten else (
                "non_finite_adapter" if any(not math.isfinite(x) for row in self.adapter.a+self.adapter.b for x in row)
                else "no_held_out_improvement"
            )
            self.adapter=before
        else:
            self.adapter.version=version_before+1
            if self.checkpoint_store:
                self.checkpoint_store.save(self.adapter,task.task_id)
            self.register_retention_suite(task.task_id,task.validation)
        return ContinualLearningReport(
            task_id=task.task_id,accepted=accepted,
            adapter_version_before=version_before,adapter_version_after=self.adapter.version,
            baseline_validation_mse=baseline,candidate_validation_mse=candidate,
            retention_before=retention_before,retention_after=retention_after,
            rollback_reason=reason,epochs=epochs,
        )

    def rollback(self,version:int)->None:
        if self.checkpoint_store is None:
            raise ValueError("rollback requires an AdapterCheckpointStore")
        with closing(self.checkpoint_store._connect()) as db:
            row=db.execute("SELECT payload_json FROM adapter_checkpoints WHERE version=?",(version,)).fetchone()
            if row is None:raise ValueError("adapter checkpoint not found")
            data=json.loads(row["payload_json"])
            self.adapter=LowRankAdapter(data["a"],data["b"],data["version"])
            db.execute("UPDATE adapter_checkpoints SET active=0")
            db.execute("UPDATE adapter_checkpoints SET active=1 WHERE version=?",(version,))
            db.execute("INSERT INTO adapter_events(event_type,version,payload_json,created_at) VALUES(?,?,?,?)",(
                "adapter.rollback",version,json.dumps({"rollback_to":version}),_now()))
