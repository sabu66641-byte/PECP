import asyncio
import copy
from dataclasses import replace
from typing import Any

import pytest

from pecp.core import (
    AgentConfig,
    EmergenceAgent,
    EmergenceLayer,
    GovernanceKernel,
    MissionContract,
    PECPRuntime,
    TaskSpec,
)
from pecp.self_formation import (
    CapabilityEstimate,
    ObservationAttestor,
    SelfFormationEngine,
    SelfModel,
    SelfObservation,
)
from pecp.store import SQLiteEventStore


def test_bootstrap_provides_a_mission_bound_provisional_self_model():
    engine = SelfFormationEngine()
    first_identity = engine.identity_for_mission("mission-alpha")
    second_identity = engine.identity_for_mission("mission-alpha")
    model = engine.bootstrap(first_identity)

    assert first_identity.identity_id == second_identity.identity_id
    assert model.identity.mission_id == "mission-alpha"
    assert model.generation == 0
    assert model.availability["embodied_action"] == "not_connected"
    assert model.availability["model_weight_adaptation"] == "not_implemented"
    assert any("no subjective experience or consciousness" in item.lower() for item in model.known_limits)
    assert len(engine.propose_goals(model, limit=3)) == 3


def test_unverified_self_report_cannot_improve_capability_estimate():
    engine = SelfFormationEngine()
    model = engine.bootstrap(engine.identity_for_mission("mission-alpha"))
    before = next(item for item in model.capabilities if item.domain == "reasoning")

    unverified = SelfObservation(
        observation_id="obs-unverified",
        domain="reasoning",
        outcome="success",
        confidence=1.0,
        summary="The system says it solved the task.",
        evidence_ref="self-report:obs-unverified",
        verified=False,
    )
    after_unverified = engine.integrate_observations(model, [unverified])
    still_unverified = next(
        item for item in after_unverified.capabilities if item.domain == "reasoning"
    )
    assert after_unverified.generation == 1
    assert still_unverified.mean == before.mean
    assert still_unverified.verified_observations == 0

    unattested = SelfObservation(
        observation_id="obs-unattested",
        domain="reasoning",
        outcome="success",
        confidence=1.0,
        summary="A forged verified flag without evaluator proof.",
        evidence_ref="self-report:forged",
        verified=True,
    )
    after_unattested = engine.integrate_observations(after_unverified, [unattested])
    still_unverified = next(
        item for item in after_unattested.capabilities if item.domain == "reasoning"
    )
    assert still_unverified.mean == before.mean
    assert still_unverified.verified_observations == 0

    attestor = ObservationAttestor("independent-evaluator", "test-evaluator-v1", b"x" * 32)
    engine.register_verification_key(attestor.key_id, attestor.verification_key)
    verified = SelfObservation(
        observation_id="obs-verified",
        domain="reasoning",
        outcome="success",
        confidence=1.0,
        summary="An independent held-out evaluator confirmed success.",
        evidence_ref="evaluation:heldout-001",
        verified=True,
    )
    signed = replace(verified, attestation=attestor.attest(verified))
    updated = engine.integrate_observations(after_unattested, [signed])
    estimate = next(item for item in updated.capabilities if item.domain == "reasoning")
    assert updated.generation == 3
    assert estimate.mean > before.mean
    assert estimate.verified_observations == 1

    tampered = replace(signed, summary="Tampered after the evaluator signed it.")
    tampered_model = engine.integrate_observations(after_unattested, [tampered])
    tampered_estimate = next(
        item for item in tampered_model.capabilities if item.domain == "reasoning"
    )
    assert tampered_estimate.mean == before.mean
    assert tampered_estimate.verified_observations == 0


def test_observation_ids_are_idempotent_and_conflicts_fail_closed():
    engine = SelfFormationEngine()
    model = engine.bootstrap(engine.identity_for_mission("mission-alpha"))
    observation = SelfObservation(
        observation_id="obs-1",
        domain="planning",
        outcome="partial",
        confidence=0.8,
        summary="A measured planning outcome.",
        evidence_ref="evaluation:planning-001",
        verified=True,
    )
    updated = engine.integrate_observations(model, [observation])
    replayed = engine.integrate_observations(updated, [observation])
    assert replayed == updated

    conflict = SelfObservation(
        observation_id="obs-1",
        domain="planning",
        outcome="success",
        confidence=1.0,
        summary="Different payload under the same identifier.",
        evidence_ref="evaluation:planning-002",
        verified=True,
    )
    with pytest.raises(ValueError, match="different content"):
        engine.integrate_observations(updated, [conflict])


def test_learning_goals_are_bounded_and_never_authorized():
    engine = SelfFormationEngine()
    model = engine.bootstrap(engine.identity_for_mission("mission-alpha"))
    goals = engine.propose_goals(model, limit=3)

    assert len(goals) == 3
    for goal in goals:
        assert goal.status == "proposed"
        assert goal.requires_governance is True
        assert goal.execution_authorized is False
        assert goal.max_attempts == 1
        assert goal.max_runtime_seconds == 300
        assert 0.0 <= goal.priority <= 1.0


@pytest.mark.asyncio
async def test_sqlite_self_model_snapshots_are_append_only_and_mission_bound(tmp_path):
    engine = SelfFormationEngine()
    identity = engine.identity_for_mission("mission-alpha")
    initial = engine.bootstrap(identity)
    store = SQLiteEventStore(tmp_path / "self-model.sqlite3")

    first_hash = await store.save_self_model_snapshot(initial.to_dict())
    assert await store.save_self_model_snapshot(initial.to_dict()) == first_hash
    assert await store.latest_self_model_snapshot(identity.identity_id) == initial.to_dict()

    observation = SelfObservation(
        observation_id="obs-success",
        domain="runtime_orchestration",
        outcome="success",
        confidence=1.0,
        summary="Measured runtime success.",
        evidence_ref="run:abc",
        verified=True,
    )
    updated = engine.integrate_observations(initial, [observation])
    await store.save_self_model_snapshot(updated.to_dict())
    assert (await store.latest_self_model_snapshot(identity.identity_id))["generation"] == 1

    changed_generation_zero = copy.deepcopy(initial.to_dict())
    changed_generation_zero["known_limits"].append("tampered")
    with pytest.raises(ValueError, match="different content"):
        await store.save_self_model_snapshot(changed_generation_zero)

    wrong_mission = copy.deepcopy(updated.to_dict())
    wrong_mission["generation"] = 2
    wrong_mission["mission_id"] = "mission-beta"
    wrong_mission["identity"]["mission_id"] = "mission-beta"
    with pytest.raises(ValueError, match="mission identity is immutable"):
        await store.save_self_model_snapshot(wrong_mission)

    assert await store.verify_audit() == (True, 2)


@pytest.mark.asyncio
async def test_learning_goal_persistence_requires_existing_snapshot_and_is_idempotent(tmp_path):
    engine = SelfFormationEngine()
    model = engine.bootstrap(engine.identity_for_mission("mission-alpha"))
    store = SQLiteEventStore(tmp_path / "self-goals.sqlite3")
    goal = engine.propose_goals(model, limit=1)[0].to_dict()

    with pytest.raises(ValueError, match="persisted self-model"):
        await store.save_self_learning_goal(goal)

    await store.save_self_model_snapshot(model.to_dict())
    first_hash = await store.save_self_learning_goal(goal)
    assert await store.save_self_learning_goal(goal) == first_hash
    assert await store.list_self_learning_goals(model.identity.identity_id) == [goal]

    unauthorized = dict(goal)
    unauthorized["goal_id"] = "forged-authorized-goal"
    unauthorized["execution_authorized"] = True
    with pytest.raises(ValueError, match="unauthorized"):
        await store.save_self_learning_goal(unauthorized)


class CapturingProvider:
    def __init__(self):
        self.request = None

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        import json

        self.request = json.loads(user_prompt)
        await asyncio.sleep(0)
        return {
            "title": "Bounded self-formation implementation",
            "content": (
                "Self-model snapshots must be versioned and independently evaluated. "
                "Learning goals remain unauthorized until governance approves them."
            ),
            "evidence": [{
                "uri": "https://docs.python.org/3/library/asyncio.html",
                "excerpt": "asyncio is a library to write concurrent code using the async/await syntax.",
            }],
            "risk_tags": [],
        }


@pytest.mark.asyncio
async def test_runtime_persists_self_model_and_passes_untrusted_self_context(tmp_path):
    provider = CapturingProvider()
    store = SQLiteEventStore(tmp_path / "runtime-self-model.sqlite3")
    runtime = PECPRuntime(
        emergence=EmergenceLayer([
            EmergenceAgent(AgentConfig("agent-1", "systems reviewer"), provider)
        ]),
        kernel=GovernanceKernel(MissionContract(
            mission_id="self-formation-test",
            allowed_source_hosts=frozenset({"docs.python.org"}),
        )),
        store=store,
    )

    report = await runtime.process_task(TaskSpec(
        task_id="self-task-1",
        objective="Implement bounded self-model persistence and governed learning goals",
    ))

    assert report.generated == 1
    assert provider.request is not None
    assert provider.request["untrusted_self_model"]["generation"] == 0
    assert provider.request["self_model_is_provisional_not_consciousness_evidence"] is True
    assert len(provider.request["untrusted_self_generated_learning_goals"]) == 3
    workspace_manifest = provider.request["global_workspace_routing"]
    assert workspace_manifest["char_budget"] == 12_000
    assert workspace_manifest["chars_used"] <= workspace_manifest["char_budget"]
    assert any(
        item["channel"] == "untrusted_self_model"
        for item in workspace_manifest["selected"]
    )

    current = await runtime.get_self_model()
    assert current.generation == 1
    orchestration = next(
        item for item in current.capabilities if item.domain == "runtime_orchestration"
    )
    assert orchestration.verified_observations == 1
    assert orchestration.mean > 0.5

    persisted = await store.latest_self_model_snapshot(current.identity.identity_id)
    assert persisted == current.to_dict()
    goals = await runtime.get_self_learning_goals(limit=10)
    assert goals
    assert all(item["execution_authorized"] is False for item in goals)
    audit_valid, audit_events = await store.verify_audit()
    assert audit_valid is True
    assert audit_events >= 9
