"""Evidence-separated social cognition for PECP.

Observed statements/actions, inferred beliefs, and authenticated identity are
stored separately. Inference records are hypotheses about another agent, never
facts about that agent's private mental state.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SocialObservation:
    observation_id: str
    agent_id: str
    kind: str
    content: str
    source_ref: str
    observed_at: str = field(default_factory=_now)
    identity_authenticated: bool = False

    def __post_init__(self) -> None:
        for name in ("observation_id", "agent_id", "content", "source_ref", "observed_at"):
            value=getattr(self,name)
            if not isinstance(value,str) or not value.strip():
                raise ValueError(f"{name} is required")
        if self.kind not in {"statement", "action", "commitment", "outcome"}:
            raise ValueError("unsupported social observation kind")
        if type(self.identity_authenticated) is not bool:
            raise ValueError("identity_authenticated must be boolean")


@dataclass(frozen=True)
class BeliefHypothesis:
    hypothesis_id: str
    agent_id: str
    proposition: str
    supporting_observations: tuple[str, ...]
    contradicting_observations: tuple[str, ...]
    confidence: float
    alternatives: tuple[str, ...] = ()
    inferred_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        for name in ("hypothesis_id", "agent_id", "proposition"):
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():
                raise ValueError(f"{name} is required")
        if isinstance(self.confidence,bool) or not isinstance(self.confidence,(int,float)) or not math.isfinite(float(self.confidence)) or not 0<=self.confidence<=1:
            raise ValueError("confidence must be between 0 and 1")
        if not self.supporting_observations and not self.contradicting_observations:
            raise ValueError("a belief hypothesis needs evidence references")


@dataclass
class AgentSocialModel:
    agent_id: str
    identity_authenticated: bool = False
    observations: list[SocialObservation] = field(default_factory=list)
    beliefs: list[BeliefHypothesis] = field(default_factory=list)
    commitments: list[str] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)


class SocialCognition:
    """Tracks others' observable behavior and explicitly uncertain mental-state hypotheses."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentSocialModel] = {}
        self._observation_ids: dict[str, SocialObservation] = {}
        self._belief_ids: dict[str, BeliefHypothesis] = {}

    def observe(self, observation: SocialObservation) -> None:
        if not isinstance(observation, SocialObservation):
            raise ValueError("observation must be a SocialObservation")
        previous=self._observation_ids.get(observation.observation_id)
        if previous is not None:
            if previous!=observation:
                raise ValueError("observation_id already exists with different content")
            return
        model=self._agents.setdefault(observation.agent_id,AgentSocialModel(observation.agent_id))
        model.observations.append(observation)
        if observation.identity_authenticated:
            model.identity_authenticated=True
        if observation.kind=="commitment":
            model.commitments.append(observation.content)
        if observation.kind=="outcome":
            model.outcomes.append(observation.content)
        self._observation_ids[observation.observation_id]=observation

    def infer_belief(
        self,
        *,
        hypothesis_id: str,
        agent_id: str,
        proposition: str,
        supporting_observations: Sequence[str],
        contradicting_observations: Sequence[str] = (),
        alternatives: Sequence[str] = (),
        confidence: float,
    ) -> BeliefHypothesis:
        known={item.observation_id for item in self._agents.get(agent_id,AgentSocialModel(agent_id)).observations}
        support=tuple(supporting_observations)
        contradiction=tuple(contradicting_observations)
        if any(item not in known for item in support+contradiction):
            raise ValueError("inference must reference observed evidence for this agent")
        belief=BeliefHypothesis(
            hypothesis_id=hypothesis_id,agent_id=agent_id,proposition=proposition,
            supporting_observations=support,contradicting_observations=contradiction,
            confidence=confidence,alternatives=tuple(alternatives),
        )
        previous=self._belief_ids.get(hypothesis_id)
        if previous is not None:
            if previous!=belief:
                raise ValueError("hypothesis_id already exists with different content")
            return previous
        model=self._agents.setdefault(agent_id,AgentSocialModel(agent_id))
        model.beliefs.append(belief)
        self._belief_ids[hypothesis_id]=belief
        return belief

    def update_identity_authentication(self, agent_id: str, *, externally_verified: bool, receipt_ref: str) -> None:
        if externally_verified is not True or not isinstance(receipt_ref,str) or not receipt_ref.strip():
            raise ValueError("identity needs an external verification receipt")
        model=self._agents.setdefault(agent_id,AgentSocialModel(agent_id))
        model.identity_authenticated=True

    def model(self, agent_id: str) -> dict[str,Any]:
        model=self._agents.get(agent_id)
        if model is None:
            raise KeyError(agent_id)
        return {
            "agent_id":model.agent_id,
            "identity_authenticated":model.identity_authenticated,
            "observed_statements_actions_commitments": [asdict(item) for item in model.observations],
            "inferred_beliefs": [asdict(item) for item in model.beliefs],
            "commitments":list(model.commitments),
            "observed_outcomes":list(model.outcomes),
            "epistemic_boundary":(
                "Inferred beliefs are hypotheses, not direct access to private mental states. "
                "Identity is unauthenticated unless an external verification receipt exists."
            ),
        }

    def compare_commitment_outcomes(self, agent_id: str) -> dict[str,Any]:
        model=self._agents.get(agent_id)
        if model is None:
            raise KeyError(agent_id)
        return {
            "commitments":list(model.commitments),
            "outcomes":list(model.outcomes),
            "matched_text":sorted(set(model.commitments).intersection(model.outcomes)),
            "not_evidence_of_intent":True,
            "warning":"Textual match is not proof of motive, sincerity, or stable character.",
        }
