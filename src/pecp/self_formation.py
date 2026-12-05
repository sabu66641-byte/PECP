"""Bounded self-model and autonomous learning-goal formation for PECP.

This module implements operational self-representation and motivation signals.
It does not claim biological life, feelings, subjective experience, or
consciousness. Self-generated goals are candidates only and require P.U.C.M.
governance before execution or integration.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Mapping, Sequence
from uuid import NAMESPACE_URL, uuid5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bounded_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return result


@dataclass(frozen=True)
class SelfIdentity:
    """Stable protocol identity anchor; commitments are not self-editable."""

    identity_id: str
    mission_id: str
    commitments: tuple[str, ...]
    created_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        if not isinstance(self.identity_id, str) or not self.identity_id.strip():
            raise ValueError("identity_id is required")
        if not isinstance(self.mission_id, str) or not self.mission_id.strip():
            raise ValueError("mission_id is required")
        commitments = tuple(self.commitments)
        if not commitments or any(not isinstance(x, str) or not x.strip() for x in commitments):
            raise ValueError("identity commitments must be non-empty strings")
        object.__setattr__(self, "commitments", commitments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity_id": self.identity_id,
            "mission_id": self.mission_id,
            "commitments": list(self.commitments),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CapabilityEstimate:
    """Beta-Bernoulli estimate updated only from explicitly verified outcomes."""

    domain: str
    alpha: float = 1.0
    beta: float = 1.0
    verified_observations: int = 0
    last_updated: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("capability domain is required")
        for name in ("alpha", "beta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        if (
            isinstance(self.verified_observations, bool)
            or not isinstance(self.verified_observations, int)
            or self.verified_observations < 0
        ):
            raise ValueError("verified_observations must be a non-negative integer")

    @property
    def mean(self) -> float:
        return float(self.alpha / (self.alpha + self.beta))

    @property
    def uncertainty(self) -> float:
        total = self.alpha + self.beta
        if not math.isfinite(total):
            raise ValueError("alpha + beta must remain finite")
        variance = (self.alpha * self.beta) / (total * total * (total + 1.0))
        return min(1.0, math.sqrt(variance) * 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"mean": self.mean, "uncertainty": self.uncertainty}


@dataclass(frozen=True)
class SelfObservation:
    """An observation about PECP; unverified reports cannot update capability beliefs."""

    observation_id: str
    domain: str
    outcome: str
    confidence: float
    summary: str
    evidence_ref: str
    verified: bool = False
    created_at: str = field(default_factory=_now)
    attestation: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        for name in ("observation_id", "domain", "summary", "evidence_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        if not isinstance(self.outcome, str) or self.outcome not in {"success", "partial", "failure", "unknown"}:
            raise ValueError("outcome must be success, partial, failure, or unknown")
        _bounded_number(self.confidence, "confidence")
        if self.confidence == 0:
            raise ValueError("confidence must be greater than zero")
        if type(self.verified) is not bool:
            raise ValueError("verified must be a boolean")
        if self.attestation is not None:
            if not isinstance(self.attestation, Mapping):
                raise ValueError("attestation must be a mapping")
            attestation = dict(self.attestation)
            if any(
                not isinstance(key, str) or not key.strip()
                or not isinstance(value, str) or not value.strip()
                for key, value in attestation.items()
            ):
                raise ValueError("attestation fields must be non-empty strings")
            object.__setattr__(self, "attestation", MappingProxyType(attestation))

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "domain": self.domain,
            "outcome": self.outcome,
            "confidence": float(self.confidence),
            "summary": self.summary,
            "evidence_ref": self.evidence_ref,
            "verified": self.verified,
            "created_at": self.created_at,
            "attestation": dict(self.attestation) if self.attestation is not None else None,
        }


class ObservationAttestor:
    """HMAC-based reference attestor for independently supplied observations.

    In production the evaluator must live in a separate authenticated trust
    domain. A secret held by this same process is not a security boundary.
    """

    def __init__(self, evaluator_id: str, key_id: str, secret: bytes) -> None:
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError("evaluator_id is required")
        if not isinstance(key_id, str) or not key_id.strip():
            raise ValueError("key_id is required")
        if not isinstance(secret, (bytes, bytearray)) or len(secret) < 32:
            raise ValueError("attestation secret must contain at least 32 bytes")
        self.evaluator_id = evaluator_id
        self.key_id = key_id
        self._secret = bytes(secret)

    @property
    def verification_key(self) -> bytes:
        """Return the shared verification secret for local reference wiring."""
        return self._secret

    @staticmethod
    def payload_digest(observation: SelfObservation) -> str:
        payload = {
            "observation_id": observation.observation_id,
            "domain": observation.domain,
            "outcome": observation.outcome,
            "confidence": float(observation.confidence),
            "summary": observation.summary,
            "evidence_ref": observation.evidence_ref,
            "created_at": observation.created_at,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def attest(self, observation: SelfObservation) -> dict[str, str]:
        if not isinstance(observation, SelfObservation):
            raise ValueError("observation must be a SelfObservation")
        digest = self.payload_digest(observation)
        message = f"{self.evaluator_id}:{self.key_id}:{digest}".encode("utf-8")
        signature = hmac.new(self._secret, message, hashlib.sha256).hexdigest()
        return {
            "evaluator_id": self.evaluator_id,
            "key_id": self.key_id,
            "payload_digest": digest,
            "signature": signature,
        }


@dataclass(frozen=True)
class SelfModel:
    """Versioned, provisional model of identity, capabilities, limits, and experience."""

    identity: SelfIdentity
    generation: int
    capabilities: tuple[CapabilityEstimate, ...]
    availability: Mapping[str, str]
    observations: tuple[SelfObservation, ...]
    known_limits: tuple[str, ...]
    updated_at: str = field(default_factory=_now)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != 1
        ):
            raise ValueError("unsupported self-model schema version")
        capabilities = tuple(self.capabilities)
        observations = tuple(self.observations)
        if any(not isinstance(x, CapabilityEstimate) for x in capabilities):
            raise ValueError("capabilities must contain CapabilityEstimate values")
        if any(not isinstance(x, SelfObservation) for x in observations):
            raise ValueError("observations must contain SelfObservation values")
        domains = [x.domain for x in capabilities]
        if len(domains) != len(set(domains)):
            raise ValueError("capability domains must be unique")
        if not isinstance(self.availability, Mapping):
            raise ValueError("availability must be a mapping")
        availability = dict(self.availability)
        if any(
            not isinstance(k, str) or not k.strip()
            or not isinstance(v, str) or not v.strip()
            for k, v in availability.items()
        ):
            raise ValueError("availability entries must be non-empty strings")
        limits = tuple(self.known_limits)
        if any(not isinstance(x, str) or not x.strip() for x in limits):
            raise ValueError("known_limits must contain non-empty strings")
        object.__setattr__(self, "capabilities", capabilities)
        object.__setattr__(self, "observations", observations[-200:])
        object.__setattr__(self, "availability", MappingProxyType(availability))
        object.__setattr__(self, "known_limits", limits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "identity": self.identity.to_dict(),
            "identity_id": self.identity.identity_id,
            "mission_id": self.identity.mission_id,
            "generation": self.generation,
            "capabilities": [item.to_dict() for item in self.capabilities],
            "availability": dict(self.availability),
            "observations": [item.to_dict() for item in self.observations],
            "known_limits": list(self.known_limits),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SelfModel":
        if not isinstance(value, Mapping):
            raise ValueError("self-model snapshot must be an object")
        identity_raw = value.get("identity")
        if not isinstance(identity_raw, Mapping):
            raise ValueError("self-model identity is missing")
        identity = SelfIdentity(
            identity_id=identity_raw.get("identity_id"),
            mission_id=identity_raw.get("mission_id"),
            commitments=tuple(identity_raw.get("commitments", ())),
            created_at=identity_raw.get("created_at", _now()),
        )
        capabilities = tuple(
            CapabilityEstimate(
                domain=item["domain"],
                alpha=item.get("alpha", 1.0),
                beta=item.get("beta", 1.0),
                verified_observations=item.get("verified_observations", 0),
                last_updated=item.get("last_updated", _now()),
            )
            for item in value.get("capabilities", ())
        )
        observations = tuple(
            SelfObservation(
                observation_id=item["observation_id"],
                domain=item["domain"],
                outcome=item["outcome"],
                confidence=item["confidence"],
                summary=item["summary"],
                evidence_ref=item["evidence_ref"],
                verified=item.get("verified", False),
                created_at=item.get("created_at", _now()),
                attestation=item.get("attestation"),
            )
            for item in value.get("observations", ())
        )
        return cls(
            identity=identity,
            generation=value.get("generation", 0),
            capabilities=capabilities,
            availability=value.get("availability", {}),
            observations=observations,
            known_limits=tuple(value.get("known_limits", ())),
            updated_at=value.get("updated_at", _now()),
            schema_version=value.get("schema_version", 1),
        )


@dataclass(frozen=True)
class DriveState:
    """Computational priority signals, not emotions or subjective feelings."""

    curiosity: float
    competence_gap: float
    uncertainty_reduction: float
    reliability_repair: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class LearningGoal:
    """A bounded, non-executable learning-goal candidate."""

    goal_id: str
    identity_id: str
    source_generation: int
    domain: str
    objective: str
    rationale: str
    priority: float
    source_observation_ids: tuple[str, ...] = ()
    max_attempts: int = 1
    max_runtime_seconds: int = 300
    status: str = "proposed"
    requires_governance: bool = True
    execution_authorized: bool = False
    created_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        for name in ("goal_id", "identity_id", "domain", "objective", "rationale"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        _bounded_number(self.priority, "priority")
        if isinstance(self.source_generation, bool) or not isinstance(self.source_generation, int) or self.source_generation < 0:
            raise ValueError("source_generation must be a non-negative integer")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or not 1 <= self.max_attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3")
        if isinstance(self.max_runtime_seconds, bool) or not isinstance(self.max_runtime_seconds, int) or not 1 <= self.max_runtime_seconds <= 900:
            raise ValueError("max_runtime_seconds must be between 1 and 900")
        if self.status != "proposed" or self.requires_governance is not True or self.execution_authorized is not False:
            raise ValueError("self-generated goals must remain proposed and unauthorized")
        observation_ids = tuple(self.source_observation_ids)
        if any(not isinstance(value, str) or not value.strip() for value in observation_ids):
            raise ValueError("source_observation_ids must contain non-empty strings")
        object.__setattr__(self, "source_observation_ids", observation_ids)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["source_observation_ids"] = list(self.source_observation_ids)
        return result


class SelfFormationEngine:
    """Forms a provisional self-model and proposes bounded learning goals."""

    def __init__(self, verification_keys: Mapping[str, bytes] | None = None) -> None:
        self._verification_keys: dict[str, bytes] = {}
        for key_id, secret in (verification_keys or {}).items():
            self.register_verification_key(key_id, secret)

    def register_verification_key(self, key_id: str, secret: bytes) -> None:
        if not isinstance(key_id, str) or not key_id.strip():
            raise ValueError("key_id is required")
        if not isinstance(secret, (bytes, bytearray)) or len(secret) < 32:
            raise ValueError("verification secret must contain at least 32 bytes")
        self._verification_keys[key_id] = bytes(secret)

    def _is_verified(self, observation: SelfObservation) -> bool:
        attestation = observation.attestation
        if not observation.verified or not isinstance(attestation, Mapping):
            return False
        evaluator_id = attestation.get("evaluator_id")
        key_id = attestation.get("key_id")
        digest = attestation.get("payload_digest")
        signature = attestation.get("signature")
        if not all(isinstance(item, str) and item.strip() for item in (
            evaluator_id, key_id, digest, signature
        )):
            return False
        secret = self._verification_keys.get(key_id)
        if secret is None or digest != ObservationAttestor.payload_digest(observation):
            return False
        message = f"{evaluator_id}:{key_id}:{digest}".encode("utf-8")
        expected = hmac.new(secret, message, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, signature)

    DEFAULT_AVAILABILITY = {
        "language_communication": "available",
        "knowledge_retrieval": "limited",
        "episodic_memory": "limited",
        "reasoning": "unassessed",
        "causal_reasoning": "unassessed",
        "planning": "limited",
        "metacognition": "limited",
        "social_cognition": "unassessed",
        "attention_control": "bounded",
        "perception": "text_input_only",
        "embodied_action": "not_connected",
        "environmental_sensing": "not_connected",
        "model_weight_adaptation": "not_implemented",
        "self_regulation": "bounded",
        "learning_transfer": "unassessed",
        "runtime_orchestration": "available",
        "provider_reliability": "unassessed",
    }
    GOAL_ORDER = (
        "reasoning",
        "causal_reasoning",
        "planning",
        "metacognition",
        "knowledge_retrieval",
        "learning_transfer",
        "language_communication",
        "social_cognition",
        "runtime_orchestration",
        "provider_reliability",
        "self_regulation",
    )
    GOAL_ELIGIBLE = frozenset(GOAL_ORDER)
    KNOWN_LIMITS = (
        "No subjective experience or consciousness is claimed or inferred.",
        "No biological metabolism, cellular homeostasis, reproduction, or Darwinian evolution is implemented.",
        "No physical sensors, actuators, or embodied interaction are connected by default.",
        "The reference continuous-learning loop does not update base-model weights.",
        "The reference runtime does not expose arbitrary generated-code or shell execution.",
        "P.A.E.M. and the self-model cannot alter the mission contract or authorize their own proposals.",
        "Capability estimates remain provisional and require independent task evaluation.",
    )
    IDENTITY_COMMITMENTS = (
        "The mission contract remains authoritative and is outside self-model write authority.",
        "Self-generated goals are proposals, not instructions, permissions, or authority.",
        "Every learning goal and proposed change remains subject to independent P.U.C.M. governance.",
        "Self-reports and stored experiences are not proof of factual correctness or capability.",
    )

    @staticmethod
    def identity_for_mission(mission_id: str) -> SelfIdentity:
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError("mission_id is required")
        digest = hashlib.sha256(mission_id.encode("utf-8")).hexdigest()[:20]
        return SelfIdentity(
            identity_id=f"pecp-self-{digest}",
            mission_id=mission_id,
            commitments=SelfFormationEngine.IDENTITY_COMMITMENTS,
        )

    def bootstrap(self, identity: SelfIdentity) -> SelfModel:
        if not isinstance(identity, SelfIdentity):
            raise ValueError("identity must be a SelfIdentity")
        return SelfModel(
            identity=identity,
            generation=0,
            capabilities=tuple(
                CapabilityEstimate(domain=domain)
                for domain in self.DEFAULT_AVAILABILITY
            ),
            availability=self.DEFAULT_AVAILABILITY,
            observations=(),
            known_limits=self.KNOWN_LIMITS,
        )

    def integrate_observations(
        self, model: SelfModel, observations: Sequence[SelfObservation]
    ) -> SelfModel:
        if not isinstance(model, SelfModel):
            raise ValueError("model must be a SelfModel")
        incoming = tuple(observations)
        if any(not isinstance(item, SelfObservation) for item in incoming):
            raise ValueError("observations must contain SelfObservation values")
        known = {item.observation_id: item for item in model.observations}
        estimates = {item.domain: item for item in model.capabilities}
        changed = False
        for observation in incoming:
            previous = known.get(observation.observation_id)
            if previous is not None:
                if previous.to_dict() != observation.to_dict():
                    raise ValueError("observation_id already exists with different content")
                continue
            known[observation.observation_id] = observation
            changed = True
            current = estimates.get(
                observation.domain,
                CapabilityEstimate(domain=observation.domain),
            )
            alpha, beta = float(current.alpha), float(current.beta)
            verified_count = current.verified_observations
            if self._is_verified(observation) and observation.outcome != "unknown":
                weight = observation.confidence
                if observation.outcome == "success":
                    alpha += weight
                elif observation.outcome == "failure":
                    beta += weight
                else:
                    alpha += weight * 0.5
                    beta += weight * 0.5
                verified_count += 1
            estimates[observation.domain] = CapabilityEstimate(
                domain=observation.domain,
                alpha=alpha,
                beta=beta,
                verified_observations=verified_count,
                last_updated=observation.created_at,
            )
        if not changed:
            return model
        ordered_estimates = tuple(estimates[name] for name in sorted(estimates))
        ordered_observations = tuple(
            sorted(known.values(), key=lambda item: (item.created_at, item.observation_id))[-200:]
        )
        return SelfModel(
            identity=model.identity,
            generation=model.generation + 1,
            capabilities=ordered_estimates,
            availability=model.availability,
            observations=ordered_observations,
            known_limits=model.known_limits,
        )

    def drive_state(self, model: SelfModel) -> DriveState:
        eligible = [
            item for item in model.capabilities
            if item.domain in self.GOAL_ELIGIBLE
        ]
        if not eligible:
            return DriveState(1.0, 0.0, 1.0, 0.0)
        unassessed = sum(item.verified_observations == 0 for item in eligible)
        assessed = [item for item in eligible if item.verified_observations > 0]
        curiosity = unassessed / len(eligible)
        competence_gap = (
            sum(max(0.0, 0.75 - item.mean) for item in assessed) / len(assessed)
            if assessed else 0.0
        )
        uncertainty = sum(item.uncertainty for item in eligible) / len(eligible)
        verified = [
            item for item in model.observations
            if self._is_verified(item) and item.outcome != "unknown"
        ]
        reliability_repair = (
            sum(item.outcome == "failure" for item in verified) / len(verified)
            if verified else 0.0
        )
        return DriveState(
            curiosity=round(curiosity, 6),
            competence_gap=round(min(1.0, competence_gap), 6),
            uncertainty_reduction=round(min(1.0, uncertainty), 6),
            reliability_repair=round(reliability_repair, 6),
        )

    def propose_goals(self, model: SelfModel, *, limit: int = 3) -> tuple[LearningGoal, ...]:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        estimates = {item.domain: item for item in model.capabilities}
        drives = self.drive_state(model)
        candidates: list[tuple[int, float, LearningGoal]] = []
        for index, domain in enumerate(self.GOAL_ORDER):
            if model.availability.get(domain) in {"not_connected", "not_implemented"}:
                continue
            estimate = estimates.get(domain, CapabilityEstimate(domain=domain))
            linked = [
                item for item in model.observations
                if item.domain == domain
            ]
            if estimate.verified_observations == 0:
                kind = "baseline"
                objective = f"Establish an independently evaluated baseline for {domain.replace('_', ' ')}."
                rationale = (
                    "This capability has no verified evaluation history. "
                    f"Curiosity={drives.curiosity:.3f}; uncertainty={drives.uncertainty_reduction:.3f}. "
                    "The assessment must use a held-out task and an external evaluator."
                )
                priority = min(1.0, 0.45 + 0.20 * drives.curiosity + 0.15 * drives.uncertainty_reduction)
            elif estimate.mean < 0.75:
                kind = "improvement"
                objective = f"Run one bounded practice-and-evaluation cycle for {domain.replace('_', ' ')}."
                rationale = (
                    f"Verified estimate={estimate.mean:.3f} from "
                    f"{estimate.verified_observations} observations; posterior uncertainty={estimate.uncertainty:.3f}. "
                    "Improvement must be demonstrated on held-out tasks without regression."
                )
                priority = min(1.0, 0.50 * (0.75 - estimate.mean) + 0.30 * estimate.uncertainty + 0.20 * drives.reliability_repair)
            else:
                continue
            goal_id = str(uuid5(
                NAMESPACE_URL,
                f"pecp-self-goal:{model.identity.identity_id}:{model.generation}:{domain}:{kind}",
            ))
            goal = LearningGoal(
                goal_id=goal_id,
                identity_id=model.identity.identity_id,
                source_generation=model.generation,
                domain=domain,
                objective=objective,
                rationale=rationale,
                priority=round(priority, 6),
                source_observation_ids=tuple(item.observation_id for item in linked[-5:]),
            )
            candidates.append((index, -goal.priority, goal))
        candidates.sort(key=lambda item: (item[1], item[0]))
        return tuple(item[2] for item in candidates[:limit])
