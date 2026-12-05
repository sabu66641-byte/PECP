import pytest

from pecp.cognitive_memory import (
    CognitiveMemoryStore, Episode, ProceduralSkill, ProspectiveIntention,
    SemanticFact, SkillStep,
)


def test_episode_memory_persists_across_connections_and_filters_trust(tmp_path):
    path=tmp_path/"memory.sqlite3"
    store=CognitiveMemoryStore(path)
    store.add_episode(Episode(
        "e1","2026-12-06T00:00:00+00:00","A verified action was completed",
        {"task":"test"},"success","eval:e1",0.9,"approved"
    ))
    store.add_episode(Episode(
        "e2","2026-12-06T00:00:01+00:00","An unreviewed claim was recorded",
        {"task":"test"},"unknown","log:e2",0.4,"untrusted"
    ))
    reopened=CognitiveMemoryStore(path)
    assert len(reopened.search_episodes("",limit=10))==2
    assert [x["episode_id"] for x in reopened.search_episodes("",include_untrusted=False)]==["e1"]


def test_episode_memory_rejects_duplicate_id_payload_conflict():
    store=CognitiveMemoryStore(":memory:")
    first=Episode("e1","time","event",{},"success","ref",0.8,"untrusted")
    assert store.add_episode(first) is True
    assert store.add_episode(first) is False
    altered=Episode("e1","time","different event",{},"success","ref",0.8,"untrusted")
    with pytest.raises(ValueError,match="different content"):
        store.add_episode(altered)


def test_semantic_memory_requires_review_for_conflicts_and_supersedes(tmp_path):
    store=CognitiveMemoryStore(tmp_path/"semantic.sqlite3")
    first=SemanticFact("f1","PECP","status","stable","source:1",0.9,status="active")
    store.add_semantic_fact(first)
    conflict=SemanticFact("f2","PECP","status","unstable","source:2",0.8,status="candidate")
    result=store.add_semantic_fact(conflict)
    assert result["requires_review"] is True
    assert result["conflicts"]==["f1"]
    with pytest.raises(ValueError,match="only a candidate"):
        store.promote_semantic_fact("f1",authorization_ref="review:1")
    store.promote_semantic_fact("f2",authorization_ref="review:2")
    facts=store.query_semantic_facts("PECP","status",include_candidates=True,include_history=True)
    by_id={x["fact_id"]:x for x in facts}
    assert by_id["f1"]["status"]=="superseded"
    assert by_id["f2"]["status"]=="active"


def test_procedural_skill_is_approved_and_executes_only_allowlisted_operations():
    store=CognitiveMemoryStore(":memory:")
    skill=ProceduralSkill(
        "skill-1","Recall then compare","A bounded memory-only procedure","memory",
        (
            SkillStep("recall_episode",{"output":"episodes","query":"deployment","limit":3}),
            SkillStep("check_present",{"output":"has_episodes","key":"episodes"}),
        ),
        ("review:source-1",),
    )
    store.add_skill(skill)
    with pytest.raises(ValueError,match="not governance-approved"):
        store.execute_skill("skill-1",{})
    with pytest.raises(ValueError,match="authorization"):
        store.authorize_skill("skill-1",authorization_ref="")
    store.authorize_skill("skill-1",authorization_ref="P.U.C.M.:skill-approval-1")
    result=store.execute_skill("skill-1",{})
    assert result["success"] is True
    assert result["result"]["has_episodes"] is False
    assert result["effects"]=="memory-only"
    with pytest.raises(ValueError,match="unsupported skill operation"):
        SkillStep("execute_shell",{"command":"never"})


def test_prospective_memory_requires_governance_before_due_execution():
    store=CognitiveMemoryStore(":memory:")
    item=ProspectiveIntention("i1","Review a learning result","2000-01-01T00:00:00+00:00","goal:g1")
    store.schedule_intention(item)
    assert store.due_intentions(now="2099-01-01T00:00:00+00:00")==[]
    with pytest.raises(ValueError,match="approved P.U.C.M."):
        store.authorize_intention("i1",decision_status="pending_review",authorization_ref="review")
    store.authorize_intention("i1",decision_status="approved",authorization_ref="P.U.C.M.:intention-1")
    assert len(store.due_intentions(now="2099-01-01T00:00:00+00:00"))==1
    store.complete_intention("i1",completion_ref="run:done")
    assert store.due_intentions(now="2099-01-01T00:00:00+00:00")==[]


def test_metacognitive_ledger_is_persistent_and_scores_outcomes():
    path=":memory:"
    store=CognitiveMemoryStore(path)
    store.record_metacognitive_forecast({
        "forecast_id":"f1","domain":"planning","probability":0.9,
        "event_description":"held-out task succeeds",
    })
    store.record_metacognitive_outcome({
        "forecast_id":"f1","occurred":True,"evaluator_id":"eval-1","evidence_ref":"eval:1",
    })
    report=store.metacognitive_calibration_report(bins=5)
    assert report["sample_count"]==1
    assert report["brier_score"]==0.01
    with pytest.raises(ValueError,match="immutable"):
        store.record_metacognitive_outcome({
            "forecast_id":"f1","occurred":False,"evaluator_id":"eval-1","evidence_ref":"eval:2",
        })


def test_procedural_skill_can_be_induced_from_repeated_successful_episodes():
    store=CognitiveMemoryStore(":memory:")
    trace=[
        {"op":"read_context","args":{"output":"candidate","key":"item"}},
        {"op":"check_present","args":{"output":"present","key":"candidate"}},
    ]
    for episode_id in ("episode-a","episode-b"):
        store.add_episode(Episode(
            episode_id,"2026-12-06T00:00:00+00:00","Repeated successful review",
            {"skill_steps":trace,"reviewed":True},"success",f"run:{episode_id}",0.95,"untrusted",
        ))

    skill=store.induce_skill_from_episodes(
        ["episode-a","episode-b"],skill_id="induced-review",
        name="Repeated review procedure",
        description="A closed declarative procedure induced from repeated outcomes",
        domain="review",
    )
    assert skill.status=="candidate"
    assert skill.steps==tuple(
        SkillStep(item["op"],item["args"]) for item in trace
    )
    with pytest.raises(ValueError,match="not governance-approved"):
        store.execute_skill("induced-review",{"item":"record"})
    store.authorize_skill("induced-review",authorization_ref="P.U.C.M.:skill-review")
    result=store.execute_skill("induced-review",{"item":"record"})
    assert result["success"] is True
    assert result["result"]["present"] is True


def test_skill_induction_rejects_inconsistent_or_unsuccessful_experience():
    store=CognitiveMemoryStore(":memory:")
    first=[{"op":"check_present","args":{"output":"present","key":"item"}}]
    second=[{"op":"read_context","args":{"output":"copy","key":"item"}}]
    store.add_episode(Episode("episode-a","t1","first",{"skill_steps":first},"success","run:a"))
    store.add_episode(Episode("episode-b","t2","second",{"skill_steps":second},"success","run:b"))
    with pytest.raises(ValueError,match="repeatable procedure"):
        store.induce_skill_from_episodes(
            ["episode-a","episode-b"],skill_id="bad-skill",
            name="Bad skill",description="Inconsistent trace",domain="review",
        )

    store.add_episode(Episode("episode-c","t3","failure",{"skill_steps":first},"failure","run:c"))
    with pytest.raises(ValueError,match="successful source episodes"):
        store.induce_skill_from_episodes(
            ["episode-a","episode-c"],skill_id="failed-skill",
            name="Failed skill",description="Includes unsuccessful trace",domain="review",
        )
