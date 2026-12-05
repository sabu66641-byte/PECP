import pytest

from pecp.autonomy import BoundedLearningOrchestrator, LearningTask


class SuccessfulExecutor:
    async def execute(self, task):
        return {"success": True, "cost_units": 2.0, "learned": task["domain"]}


class FailsOnceExecutor:
    def __init__(self):
        self.calls=0

    async def execute(self, task):
        self.calls+=1
        if self.calls==1:
            return {"success":False,"cost_units":1.0,"reason":"evaluation_failed"}
        return {"success":True,"cost_units":1.0}


@pytest.mark.asyncio
async def test_learning_task_cannot_run_before_governance_approval(tmp_path):
    queue=BoundedLearningOrchestrator(tmp_path/"tasks.sqlite3")
    task=LearningTask("task-1","goal-1","reasoning","evaluate reasoning",{"suite":"heldout"})
    queue.propose(task)
    assert await queue.run_next(SuccessfulExecutor()) is None
    with pytest.raises(ValueError,match="only an approved"):
        queue.authorize("task-1",decision_status="pending_review",authorization_ref="pending:1")
    queue.authorize("task-1",decision_status="approved",authorization_ref="P.U.C.M.:approve:1")
    result=await queue.run_next(SuccessfulExecutor())
    assert result["status"]=="completed"
    stored=queue.get("task-1")
    assert stored["status"]=="completed"
    assert stored["attempts"]==1
    assert len(queue.events("task-1"))==3


@pytest.mark.asyncio
async def test_retries_are_bounded_and_require_a_new_governance_receipt(tmp_path):
    queue=BoundedLearningOrchestrator(tmp_path/"retry.sqlite3")
    queue.propose(LearningTask(
        "task-2","goal-2","planning","practice planning",{},
        max_attempts=2,budget_units=5.0,
    ))
    queue.authorize("task-2",decision_status="approved",authorization_ref="approval:first")
    executor=FailsOnceExecutor()
    first=await queue.run_next(executor)
    assert first["status"]=="failed"
    with pytest.raises(ValueError,match="new approved"):
        queue.retry("task-2",decision_status="pending_review",authorization_ref="pending")
    queue.retry("task-2",decision_status="approved",authorization_ref="approval:second")
    second=await queue.run_next(executor)
    assert second["status"]=="completed"
    assert queue.get("task-2")["attempts"]==2
    with pytest.raises(ValueError,match="attempt limit"):
        queue.retry("task-2",decision_status="approved",authorization_ref="approval:third")


@pytest.mark.asyncio
async def test_task_budget_and_timeout_fail_closed(tmp_path):
    queue=BoundedLearningOrchestrator(tmp_path/"budget.sqlite3")
    queue.propose(LearningTask(
        "task-3","goal-3","retrieval","refresh memory",{},
        budget_units=1.0,timeout_seconds=1.0,
    ))
    queue.authorize("task-3",decision_status="approved",authorization_ref="approval:budget")
    class OverBudget:
        async def execute(self, task):
            return {"success":True,"cost_units":2.0}
    result=await queue.run_next(OverBudget())
    assert result["status"]=="failed"
    assert "exceeded" in result["result"]["error"]
