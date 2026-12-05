import pytest

from pecp.continual_learning import (
    AdapterCheckpointStore, ContinualTask, LowRankContinualLearner, RegressionExample,
)


def linear_task(task_id, sign=1.0):
    train=tuple(
        RegressionExample((x,),(sign*2.0*x,))
        for x in (-1.0,-0.8,-0.6,-0.4,-0.2,0.2,0.4,0.6,0.8,1.0)
    )
    validation=tuple(
        RegressionExample((x,),(sign*2.0*x,))
        for x in (-0.9,-0.5,-0.1,0.1,0.5,0.9)
    )
    return ContinualTask(task_id,train,validation)


def test_low_rank_adapter_learns_while_base_weights_remain_frozen(tmp_path):
    checkpoints=AdapterCheckpointStore(tmp_path/"adapters.sqlite3")
    learner=LowRankContinualLearner(
        base_weights=((0.0,),),rank=1,learning_rate=0.05,
        seed=13,checkpoint_store=checkpoints,
    )
    original_base=learner.base_weights
    report=learner.train_task(linear_task("positive-slope"),epochs=1200)
    assert report.accepted is True
    assert report.candidate_validation_mse < report.baseline_validation_mse
    assert learner.base_weights==original_base
    assert learner.adapter.version==1
    assert len(checkpoints.list_versions())==2
    assert checkpoints.latest_active()["version"]==1


def test_continual_learning_rolls_back_updates_that_forget_prior_tasks(tmp_path):
    checkpoints=AdapterCheckpointStore(tmp_path/"retention.sqlite3")
    learner=LowRankContinualLearner(
        base_weights=((0.0,),),rank=1,learning_rate=0.05,
        seed=13,checkpoint_store=checkpoints,
    )
    first=learner.train_task(linear_task("positive"),epochs=1200)
    assert first.accepted is True
    before=learner.evaluate(linear_task("positive").validation)
    second=learner.train_task(
        linear_task("negative",sign=-1.0),epochs=1200,
        replay_weight=0.0,max_forgetting=0.0,
    )
    assert second.accepted is False
    assert second.adapter_version_after==first.adapter_version_after
    assert learner.evaluate(linear_task("positive").validation)==pytest.approx(before)
    learner.rollback(0)
    assert learner.adapter.version==0
