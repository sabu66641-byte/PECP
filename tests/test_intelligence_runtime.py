import pytest

from pecp.autonomy import LearningTask
from pecp.causal_world import CausalObservation
from pecp.cognitive_memory import Episode, ProspectiveIntention, SemanticFact
from pecp.consciousness_lab import build_csc_trials
from pecp.continual_learning import ContinualTask, RegressionExample
from pecp.embodiment import GridWorld
from pecp.intelligence_runtime import PECPIntelligenceRuntime
from pecp.social_cognition import SocialObservation


def test_facade_composes_memory_social_causality_embodiment_and_consciousness(tmp_path):
    runtime=PECPIntelligenceRuntime(tmp_path)
    runtime.remember(Episode(
        "episode-1","2026-12-06T00:00:00+00:00","Observed a successful task",
        {"task":"integration"},"success","run:1",0.9,"untrusted",
    ))
    runtime.propose_fact(SemanticFact(
        "fact-1","PECP","mission","governed continuous adaptation","spec:1",0.9,
    ))
    runtime.approve_fact("fact-1",governance_receipt="P.U.C.M.:fact-1")
    runtime.observe_agent(SocialObservation(
        "social-1","agent-x","statement","I will review the report","conversation:1",
    ))
    runtime.infer_agent_belief(
        hypothesis_id="belief-1",agent_id="agent-x",
        proposition="agent-x may intend to review the report",
        supporting_observations=["social-1"],confidence=0.6,
    )
    assert runtime.social_model("agent-x")["inferred_beliefs"][0]["confidence"]==0.6

    world=runtime.register_world_model("world-1",{"x":(),"y":("x",)},minimum_interventions_per_parent=3)
    for i in range(-4,5):
        world_observation=CausalObservation(
            f"do-{i}",{"x":float(i),"y":1+2*float(i)},
            {"x":float(i)},f"lab:{i}","sim-lab",True,
        )
        runtime.observe_world("world-1",world_observation)
    runtime.fit_world_model("world-1")
    assert runtime.counterfactual_world(
        "world-1",{"x":1.0},cause="x",value=2.0,target="y"
    )["effect"]==pytest.approx(2.0,abs=1e-5)

    body=runtime.create_simulated_body(
        "body-1",width=5,height=5,start=(0,0),goal=(4,4),obstacles=((1,0),(1,1))
    )
    embodied=runtime.run_embodied_episode("body-1")
    assert embodied["success"] is True
    assert body.physical_actuation_enabled is False

    report=runtime.run_csc_experiment(trials=build_csc_trials(8),experiment_id="csc-1")
    assert report["phenomenal_consciousness_verdict"]=="undetermined"
    assert len(runtime.research_reports())==1

    restarted=PECPIntelligenceRuntime(tmp_path)
    assert len(restarted.recall("Observed a successful task"))==1
    assert restarted.social_model("agent-x")["inferred_beliefs"][0]["hypothesis_id"]=="belief-1"
    assert restarted.memory.causal_observations("world-1")
    assert len(restarted.research_reports(hypothesis_id="pecp-csc-001"))==1


def test_facade_runs_persistent_continual_learning_and_reloads_adapter(tmp_path):
    runtime=PECPIntelligenceRuntime(tmp_path)
    learner=runtime.create_continual_learner(
        "number-model",base_weights=((0.0,),),rank=1,learning_rate=0.05,seed=13,
    )
    train=tuple(RegressionExample((x,),(2*x,)) for x in (-1.0,-0.8,-0.6,-0.4,-0.2,0.2,0.4,0.6,0.8,1.0))
    validation=tuple(RegressionExample((x,),(2*x,)) for x in (-0.9,-0.5,-0.1,0.1,0.5,0.9))
    report=runtime.train_model_task(
        "number-model",ContinualTask("task-linear",train,validation),epochs=1200,
    )
    assert report["accepted"] is True
    expected=learner.predict((0.75,))[0]

    restarted=PECPIntelligenceRuntime(tmp_path)
    restored=restarted.create_continual_learner(
        "number-model",base_weights=((0.0,),),rank=1,learning_rate=0.05,seed=999,
    )
    assert restored.adapter.version==1
    assert restored.predict((0.75,))[0]==pytest.approx(expected)


@pytest.mark.asyncio
async def test_facade_submits_and_executes_only_approved_learning_goals(tmp_path):
    runtime=PECPIntelligenceRuntime(tmp_path)
    task=runtime.propose_learning_goal({
        "goal_id":"goal-1","domain":"reasoning","objective":"evaluate a bounded held-out reasoning suite",
        "source_generation":2,"rationale":"unassessed",
    })
    assert runtime.autonomy.get(task.task_id)["status"]=="proposed"
    with pytest.raises(ValueError,match="only an approved"):
        runtime.authorize_learning_goal(
            task.task_id,decision_status="pending_review",governance_receipt="pending:1",
        )
    runtime.authorize_learning_goal(
        task.task_id,decision_status="approved",governance_receipt="P.U.C.M.:learning-task-1",
    )
    class Evaluator:
        async def execute(self, task):
            return {"success":True,"cost_units":1.0,"held_out_tasks":4}
    result=await runtime.execute_one_learning_goal(Evaluator())
    assert result["status"]=="completed"
