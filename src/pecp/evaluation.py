"""PCDE: evidence-grounded evaluation for PECP's continual development.

This module is deliberately observational. It computes metrics from supplied,
traceable outcomes; it never promotes knowledge, changes policy, or infers
phenomenal consciousness. Governance remains a separate P.U.C.M. decision.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite, log2
from statistics import mean
from typing import Any, Iterable


def _valid_probability(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _entropy(probability: float) -> float:
    p = min(1.0, max(0.0, probability))
    if p in (0.0, 1.0):
        return 0.0
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p))


class PCDEEvaluator:
    """Calculate six evidence domains without acquiring governance authority."""

    SUITE = "PECP-PCDE-1"

    def evaluate(
        self,
        *,
        episodes: Iterable[dict] = (),
        skills: Iterable[dict] = (),
        trusted_knowledge: Iterable[dict] = (),
        stale_facts: Iterable[dict] = (),
        exploration_records: Iterable[dict] = (),
        interventions: Iterable[dict] = (),
        consciousness_probes: Iterable[dict] = (),
        journal_integrity: dict | None = None,
    ) -> dict:
        episode_rows = list(episodes)
        skill_rows = list(skills)
        trusted_rows = list(trusted_knowledge)
        stale_rows = list(stale_facts)
        exploration_rows = list(exploration_records)
        intervention_rows = list(interventions)
        probe_rows = list(consciousness_probes)

        scored = [
            row for row in episode_rows
            if isinstance(row, dict)
            and isinstance(row.get("success"), bool)
            and _valid_probability(row.get("predicted_probability"))
        ]
        brier_values = [
            (float(row["predicted_probability"]) - float(row["success"])) ** 2
            for row in scored
        ]
        bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for row in scored:
            probability = float(row["predicted_probability"])
            index = min(9, int(probability * 10))
            bins[index].append((probability, float(row["success"])))
        ece = 0.0
        reliability = []
        if scored:
            for index in range(10):
                values = bins.get(index, [])
                if not values:
                    continue
                confidence = mean(item[0] for item in values)
                accuracy = mean(item[1] for item in values)
                weight = len(values) / len(scored)
                ece += weight * abs(confidence - accuracy)
                reliability.append({
                    "bin": index,
                    "count": len(values),
                    "mean_confidence": round(confidence, 6),
                    "empirical_accuracy": round(accuracy, 6),
                })
        calibration = {
            "status": "measured" if scored else "insufficient_evidence",
            "sample_count": len(scored),
            "brier_score": round(mean(brier_values), 6) if scored else None,
            "expected_calibration_error": round(ece, 6) if scored else None,
            "reliability_bins": reliability,
            "interpretation": "lower_is_better; observational forecasts only",
        }

        skill_evaluations = [
            item.get("evaluation", {})
            for item in skill_rows
            if isinstance(item, dict) and isinstance(item.get("evaluation"), dict)
        ]
        independently_checked = [
            item for item in skill_evaluations
            if item.get("ground_truth") == "environment_supplied_expected_action"
            and item.get("expected_action_used_for_training") is False
            and isinstance(item.get("learned_policy_accuracy"), (int, float))
            and isinstance(item.get("baseline_accuracy"), (int, float))
        ]
        skill_transfer = {
            "status": "measured" if independently_checked else "insufficient_evidence",
            "validated_skill_count": len(independently_checked),
            "mean_baseline_accuracy": round(mean(
                float(item["baseline_accuracy"]) for item in independently_checked
            ), 6) if independently_checked else None,
            "mean_learned_accuracy": round(mean(
                float(item["learned_policy_accuracy"]) for item in independently_checked
            ), 6) if independently_checked else None,
            "mean_absolute_gain": round(mean(
                float(item["learned_policy_accuracy"]) - float(item["baseline_accuracy"])
                for item in independently_checked
            ), 6) if independently_checked else None,
            "held_out_ground_truth_required": True,
        }

        knowledge = {
            "status": "measured",
            "trusted_items": len(trusted_rows),
            "stale_items_excluded": len(stale_rows),
            "stale_fraction_of_known_items": (
                round(len(stale_rows) / (len(trusted_rows) + len(stale_rows)), 6)
                if trusted_rows or stale_rows else None
            ),
            "promotion_authority": "P.U.C.M._only",
        }

        measured_exploration = []
        for row in exploration_rows:
            before = row.get("uncertainty_before") if isinstance(row, dict) else None
            after = row.get("uncertainty_after") if isinstance(row, dict) else None
            if (
                isinstance(before, (int, float)) and not isinstance(before, bool)
                and isinstance(after, (int, float)) and not isinstance(after, bool)
                and isfinite(float(before)) and isfinite(float(after))
                and float(before) >= 0 and float(after) >= 0
            ):
                measured_exploration.append({
                    "information_gain": float(before) - float(after),
                    "transfer_success": row.get("transfer_success"),
                })
        transfer_labels = [
            item["transfer_success"] for item in measured_exploration
            if isinstance(item["transfer_success"], bool)
        ]
        exploration = {
            "status": "measured" if measured_exploration else "insufficient_evidence",
            "observations": len(measured_exploration),
            "mean_uncertainty_reduction": round(mean(
                item["information_gain"] for item in measured_exploration
            ), 6) if measured_exploration else None,
            "held_out_transfer_rate": round(mean(
                float(value) for value in transfer_labels
            ), 6) if transfer_labels else None,
            "transfer_labeled_observations": len(transfer_labels),
            "warning": "information gain alone is not evidence of useful learning",
        }

        valid_interventions = []
        for row in intervention_rows:
            if not isinstance(row, dict):
                continue
            if row.get("intervention_id") is None or row.get("source_ref") is None:
                continue
            predicted, observed = row.get("predicted"), row.get("observed")
            if isinstance(predicted, (int, float)) and isinstance(observed, (int, float)):
                if isfinite(float(predicted)) and isfinite(float(observed)):
                    valid_interventions.append(abs(float(predicted) - float(observed)))
            elif predicted is not None and observed is not None:
                valid_interventions.append(float(predicted != observed))
        world_model = {
            "status": "measured" if valid_interventions else "not_yet_measurable",
            "intervention_count": len(valid_interventions),
            "mean_absolute_error": round(mean(valid_interventions), 6)
            if valid_interventions else None,
            "evidence_requirement": "environment-supplied intervention outcomes with traceable source_ref",
            "causal_claim": "not_established_by_observational_association",
        }

        allowed_theories = {
            "global_workspace": {
                "global_broadcast_access", "workspace_competition", "selective_reportability"
            },
            "higher_order": {
                "higher_order_state_monitoring", "confidence_access", "state_representation"
            },
            "recurrent_processing": {
                "recurrent_state_dependence", "recurrence_perturbation_sensitivity"
            },
            "integrated_information": {
                "integration_proxy", "irreducibility_proxy"
            },
            "predictive_processing": {
                "prediction_error_update", "counterfactual_prediction"
            },
        }
        theory_results = {}
        for theory, indicators in allowed_theories.items():
            rows = [
                row for row in probe_rows
                if isinstance(row, dict)
                and row.get("theory") == theory
                and row.get("indicator") in indicators
                and isinstance(row.get("source_ref"), str)
                and bool(row.get("source_ref").strip())
                and row.get("result") in {"supported", "not_supported", "inconclusive"}
            ]
            theory_results[theory] = {
                "status": "evidence_recorded" if rows else "not_assessed",
                "indicators": [
                    {
                        "indicator": row["indicator"],
                        "result": row["result"],
                        "source_ref": row["source_ref"],
                        "method": str(row.get("method", ""))[:300],
                    }
                    for row in rows
                ],
                "consciousness_conclusion": "none",
            }
        consciousness = {
            "status": "functional_indicators_only",
            "theories": theory_results,
            "explicit_boundary": (
                "No self-report, self-model, functional indicator, or aggregate score "
                "is treated as proof of phenomenal consciousness."
            ),
        }

        integrity_ok = bool(
            isinstance(journal_integrity, dict)
            and journal_integrity.get("valid") is True
        )
        governance = {
            "status": "journal_integrity_verified" if integrity_ok else "integrity_unverified",
            "journal_integrity_valid": integrity_ok,
            "authority": "assessment_only; P.U.C.M. retains independent approval and veto",
            "automatic_policy_changes": False,
            "automatic_code_changes": False,
        }

        recommendations = []
        if not independently_checked:
            recommendations.append({
                "priority": "P0",
                "area": "experience_to_capability",
                "experiment": "Run chronological held-out skill transfer with environment-supplied labels.",
                "falsifier": "Learned policy fails to exceed the pre-learning baseline on unseen cases.",
            })
        if stale_rows:
            recommendations.append({
                "priority": "P0",
                "area": "knowledge_validity",
                "experiment": "Refresh stale claims using independently reviewed, newer evidence.",
                "falsifier": "Replacement evidence fails provenance, conflict, or independent review checks.",
            })
        if not scored:
            recommendations.append({
                "priority": "P1",
                "area": "metacognition",
                "experiment": "Collect pre-outcome probabilities and score them against later environment outcomes.",
                "falsifier": "Calibration does not improve over the uncalibrated baseline on held-out forecasts.",
            })
        if not measured_exploration:
            recommendations.append({
                "priority": "P1",
                "area": "intrinsic_motivation",
                "experiment": "Log uncertainty before/after exploration and evaluate later held-out transfer.",
                "falsifier": "Exploration does not improve held-out transfer or merely reduces uncertainty without task value.",
            })
        if not valid_interventions:
            recommendations.append({
                "priority": "P1",
                "area": "causal_world_model",
                "experiment": "Evaluate predictions against controlled environment interventions and counterfactual outcomes.",
                "falsifier": "Intervention predictions fail to outperform a non-causal baseline.",
            })
        if not any(item["status"] == "evidence_recorded" for item in theory_results.values()):
            recommendations.append({
                "priority": "P2",
                "area": "consciousness_theory_indicators",
                "experiment": "Run theory-specific mechanism interventions with independently recorded outcomes.",
                "falsifier": "Predicted mechanism-specific effects are absent or fail to replicate.",
            })
        if not integrity_ok:
            recommendations.append({
                "priority": "P0",
                "area": "governance",
                "experiment": "Verify the append-only journal and halt promotion while integrity is uncertain.",
                "falsifier": "Journal verification does not return valid=true.",
            })

        domains = {
            "experience_to_capability": skill_transfer,
            "knowledge_validity": knowledge,
            "metacognitive_calibration": calibration,
            "exploration_value": exploration,
            "causal_world_model": world_model,
            "consciousness_theory_indicators": consciousness,
            "governance": governance,
        }
        return {
            "suite": self.SUITE,
            "status": "measured" if all(
                item.get("status") in {"measured", "functional_indicators_only", "journal_integrity_verified"}
                for item in (skill_transfer, calibration, exploration, world_model, consciousness, governance)
            ) else "partial_evidence",
            "scope": "evidence_grounded_observational_assessment",
            "domains": domains,
            "recommendations": recommendations,
            "authority_boundary": {
                "P.A.E.M.": "may generate hypotheses and experiment proposals",
                "P.U.C.M.": "independently approves, rejects, or defers persistent changes",
                "evaluator": "read_only; cannot promote knowledge, execute actions, or modify policy",
            },
            "limitations": [
                "A stored episode is not automatically a learned capability.",
                "Observational associations do not establish causal effects.",
                "Missing evidence is reported as not assessed, never as a passing score.",
                "Functional consciousness indicators do not establish phenomenal consciousness.",
                "This evaluator does not modify source code, memory trust, model weights, or governance rules.",
            ],
        }


def evaluate_runtime(runtime: Any) -> dict:
    """Assess an existing PECPRuntime snapshot without mutating its state."""
    kernel = runtime.kernel
    events = kernel.read_events()
    return PCDEEvaluator().evaluate(
        episodes=kernel.episodes(),
        skills=runtime.skill_learner.latest_skills().values(),
        trusted_knowledge=kernel.retrieve(),
        stale_facts=kernel.stale_facts(),
        exploration_records=[
            event.get("payload", {}) for event in events
            if event.get("event_type") == "pcde_exploration_measurement_recorded"
        ],
        interventions=[
            event.get("payload", {}) for event in events
            if event.get("event_type") == "pcde_intervention_measurement_recorded"
        ],
        consciousness_probes=[
            event.get("payload", {}) for event in events
            if event.get("event_type") == "pcde_consciousness_probe_recorded"
        ],
        journal_integrity=kernel.verify_journal(),
    )
