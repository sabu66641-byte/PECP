"""Incremental, event-sourced learning without model-weight retraining.

The learner updates bounded sufficient statistics from each new measured episode.
It makes observational recommendations only: correlation is not causation and
no learned action is automatically executed.
"""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import math
from typing import Any


MAX_FEATURES = 24
MAX_CONTEXT_BUCKETS = 5_000
MAX_CONTEXT_ACTION_BUCKETS = 20_000
MAX_TASK_FAMILIES = 200
MAX_ACTIONS_PER_FAMILY = 100
MIN_PREDICTION_SUPPORT = 2
MIN_RECOMMENDATION_SUPPORT = 4
MIN_HYPOTHESIS_SUPPORT = 6
MIN_HYPOTHESIS_GAP = 0.20
MAX_HISTORY_PER_ACTION = 200
WILSON_Z = 1.645


def _features(context: Any) -> dict[str, str]:
    """Extract stable context signals; ignore identifiers that leak case identity."""
    result: dict[str, str] = {}
    excluded = {
        "id", "uuid", "nonce", "timestamp", "created_at", "recorded_at",
        "request_id", "case_id", "episode_id", "trace_id", "session_id",
    }

    def visit(value: Any, prefix: str, depth: int) -> None:
        if depth > 3 or len(result) >= MAX_FEATURES:
            return
        if isinstance(value, dict):
            for raw_key in sorted(value, key=lambda item: str(item)):
                key = str(raw_key).strip().casefold()
                if not key or key in excluded or key.endswith("_id"):
                    continue
                visit(value[raw_key], f"{prefix}.{key}" if prefix else key, depth + 1)
        elif isinstance(value, bool):
            result[prefix] = str(value).lower()
        elif isinstance(value, int):
            result[prefix] = str(value)
        elif isinstance(value, float) and math.isfinite(value):
            result[prefix] = format(value, ".12g")
        elif isinstance(value, str):
            text = value.strip().casefold()
            if text and len(text) <= 100:
                result[prefix] = text

    visit(context, "", 0)
    return result


def _wilson(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    z2 = WILSON_Z * WILSON_Z
    denominator = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denominator
    margin = (
        WILSON_Z
        * math.sqrt((p * (1.0 - p) / total) + z2 / (4.0 * total * total))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


class IncrementalExperienceLearner:
    """Learn online from outcomes and reconstruct state from the append-only journal.

    New episodes update only the affected counters. On restart, the model is
    deterministically rebuilt by replaying the experience stream; no neural
    model or repeated historical training run is required.
    """

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self._last_seq = 0
        self._episodes = 0
        self._scored = 0
        self._global: dict[tuple[str, str], list[int]] = {}
        self._context_action: dict[tuple[str, str, str, str], list[int]] = {}
        self._context_total: dict[tuple[str, str, str], list[int]] = {}
        self._family_history: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=MAX_HISTORY_PER_ACTION)
        )
        self._family_totals: dict[str, list[int]] = {}
        self._family_actions: dict[str, set[str]] = defaultdict(set)
        self._action_history: dict[tuple[str, str], deque] = defaultdict(
            lambda: deque(maxlen=MAX_HISTORY_PER_ACTION)
        )
        self._context_refs: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self._brier_sum = 0.0
        self._brier_count = 0
        self._truncated_contexts = 0
        self._truncated_context_actions = 0
        self._truncated_actions = 0
        self._truncated_families = 0

    @staticmethod
    def _increment(counter: dict, key: tuple, success: bool) -> None:
        values = counter.setdefault(key, [0, 0])
        values[1] += 1
        values[0] += int(success)

    def _apply_episode(self, episode: dict, seq: int) -> None:
        self._episodes += 1
        family = str(episode.get("task_family", "")).strip()[:100]
        action = str(episode.get("action", "")).strip()[:2_000]
        success = episode.get("success")
        if not family or not action or not isinstance(success, bool):
            return

        self._scored += 1
        family_totals = self._family_totals.setdefault(family, [0, 0])
        family_totals[1] += 1
        family_totals[0] += int(success)
        history_item = {
            "seq": seq,
            "success": success,
            "predicted_probability": episode.get("predicted_probability"),
        }
        self._family_history[family].append(history_item)

        probability = episode.get("predicted_probability")
        if (
            isinstance(probability, (int, float))
            and not isinstance(probability, bool)
            and math.isfinite(float(probability))
            and 0.0 <= float(probability) <= 1.0
        ):
            self._brier_sum += (float(probability) - float(success)) ** 2
            self._brier_count += 1

        if family not in self._family_actions and len(self._family_actions) >= MAX_TASK_FAMILIES:
            self._truncated_families += 1
            return
        actions = self._family_actions[family]
        if action not in actions and len(actions) >= MAX_ACTIONS_PER_FAMILY:
            self._truncated_actions += 1
            return
        actions.add(action)
        self._action_history[(family, action)].append(history_item)
        self._increment(self._global, (family, action), success)

        for key, value in _features(episode.get("context")).items():
            aggregate_key = (family, key, value)
            action_key = (family, key, value, action)
            if aggregate_key not in self._context_total and len(self._context_total) >= MAX_CONTEXT_BUCKETS:
                self._truncated_contexts += 1
                continue
            self._increment(self._context_total, aggregate_key, success)
            if (
                action_key not in self._context_action
                and len(self._context_action) >= MAX_CONTEXT_ACTION_BUCKETS
            ):
                self._truncated_context_actions += 1
            else:
                self._increment(self._context_action, action_key, success)
            refs = self._context_refs[aggregate_key]
            for ref in episode.get("source_refs", [])[:6]:
                if isinstance(ref, str) and ref and ref not in refs and len(refs) < 12:
                    refs.append(ref)
            if not refs:
                fallback = f"observation://pecp/episode/{seq}"
                if self.kernel._valid_ref(fallback):
                    refs.append(fallback)

    def sync(self) -> dict:
        """Replay journal events after the current in-memory cursor."""
        processed = 0
        latest_seq = self._last_seq
        for event in self.kernel.read_events():
            seq = int(event.get("seq", 0))
            if seq <= self._last_seq:
                continue
            if event.get("event_type") == "experience_recorded":
                self._apply_episode(event.get("payload", {}), seq)
                processed += 1
            latest_seq = max(latest_seq, seq)
        self._last_seq = latest_seq
        return {"events_processed": processed, "through_event_seq": self._last_seq}

    def observe_persisted(self, episode: dict) -> dict:
        """Apply a just-appended episode immediately, without refitting old data."""
        seq = int(episode.get("event_seq", 0))
        if seq <= self._last_seq:
            self.sync()
            return {"status": "already_observed", "through_event_seq": self._last_seq}
        self._apply_episode(episode, seq)
        self._last_seq = seq
        return {
            "status": "incrementally_updated" if isinstance(episode.get("success"), bool)
            else "stored_without_outcome_label",
            "through_event_seq": self._last_seq,
            "episodes_seen": self._episodes,
            "scored_episodes": self._scored,
        }

    @staticmethod
    def _estimate(values: list[int]) -> dict:
        successes, total = values
        probability = (successes + 1.0) / (total + 2.0)
        lower, upper = _wilson(successes, total)
        return {
            "successes": successes,
            "observations": total,
            "probability": round(probability, 4),
            "interval_90": {"lower": round(lower, 4), "upper": round(upper, 4)},
        }

    def predict_outcome(self, task_family: str, context: dict, action: str) -> dict:
        self.sync()
        family = str(task_family).strip()[:100]
        action_text = str(action).strip()[:2_000]
        features = _features(context if isinstance(context, dict) else {})
        candidates = []
        for key, value in features.items():
            stats = self._context_action.get((family, key, value, action_text))
            if stats and stats[1] >= MIN_PREDICTION_SUPPORT:
                candidates.append((stats[1], key, value, stats))
        if candidates:
            _, key, value, stats = sorted(
                candidates, key=lambda item: (-item[0], item[1], item[2])
            )[0]
            estimate = self._estimate(stats)
            return {
                "status": "predicted",
                "method": "incremental_context_action_beta_binomial",
                "task_family": family,
                "action": action_text,
                "matched_context": {key: value},
                **estimate,
            }

        global_stats = self._global.get((family, action_text))
        if global_stats and global_stats[1] >= MIN_RECOMMENDATION_SUPPORT:
            return {
                "status": "predicted",
                "method": "incremental_action_beta_binomial",
                "task_family": family,
                "action": action_text,
                "matched_context": {},
                **self._estimate(global_stats),
            }
        return {
            "status": "insufficient_data",
            "task_family": family,
            "action": action_text,
            "probability": None,
            "required_context_support": MIN_PREDICTION_SUPPORT,
        }

    def _drift_signals(self, family: str, action: str | None = None) -> list[dict]:
        signals = []
        histories = (
            [(action, self._action_history.get((family, action), deque()))]
            if action is not None else
            [
                (name, rows)
                for (name_family, name), rows in self._action_history.items()
                if name_family == family
            ]
        )
        for action_name, rows in histories:
            values = list(rows)
            if len(values) < 12:
                continue
            half = max(6, len(values) // 2)
            earlier = values[:-half]
            recent = values[-half:]
            if len(earlier) < 5 or len(recent) < 5:
                continue
            before = sum(item["success"] for item in earlier) / len(earlier)
            after = sum(item["success"] for item in recent) / len(recent)
            if abs(after - before) >= 0.40:
                signals.append({
                    "action": action_name,
                    "earlier_success_rate": round(before, 4),
                    "recent_success_rate": round(after, 4),
                    "earlier_observations": len(earlier),
                    "recent_observations": len(recent),
                    "signal": "possible_distribution_or_environment_drift",
                    "interpretation": "investigate_before_reusing_a_policy",
                })
        return signals

    def recommend_action(self, task_family: str, context: dict) -> dict:
        self.sync()
        family = str(task_family).strip()[:100]
        features = _features(context if isinstance(context, dict) else {})
        drift = self._drift_signals(family)
        if drift:
            return {
                "status": "abstain_drift_detected",
                "action": None,
                "task_family": family,
                "drift_signals": drift,
                "authority": "recommendation_only",
            }

        alternatives = []
        for key, value in features.items():
            rows = []
            for (candidate_family, candidate_key, candidate_value, action), stats in self._context_action.items():
                if (
                    candidate_family == family
                    and candidate_key == key
                    and candidate_value == value
                    and stats[1] >= MIN_RECOMMENDATION_SUPPORT
                ):
                    estimate = self._estimate(stats)
                    lower = estimate["interval_90"]["lower"]
                    upper = estimate["interval_90"]["upper"]
                    rows.append({
                        "action": action,
                        **estimate,
                        "lower": lower,
                        "upper": upper,
                    })
            rows.sort(key=lambda item: (-item["lower"], -item["observations"], item["action"]))
            if len(rows) < 2:
                continue
            separation = rows[0]["lower"] - rows[1]["upper"]
            alternatives.append((separation, rows[0]["observations"], key, value, rows))

        if not alternatives:
            return {
                "status": "insufficient_comparative_evidence",
                "action": None,
                "task_family": family,
                "minimum_support_per_action": MIN_RECOMMENDATION_SUPPORT,
                "minimum_compared_actions": 2,
                "authority": "recommendation_only",
            }
        separation, _, key, value, rows = sorted(
            alternatives, key=lambda item: (-item[0], -item[1], item[2], item[3])
        )[0]
        if separation <= 0.0:
            return {
                "status": "uncertain",
                "action": None,
                "task_family": family,
                "matched_context": {key: value},
                "alternatives": rows,
                "reason": "90_percent_wilson_intervals_overlap",
                "authority": "recommendation_only",
            }
        winner = rows[0]
        return {
            "status": "recommendation",
            "action": winner["action"],
            "task_family": family,
            "matched_context": {key: value},
            "probability": winner["probability"],
            "interval_90": winner["interval_90"],
            "observations": winner["observations"],
            "comparative_separation": round(separation, 4),
            "alternatives": rows,
            "method": "incremental_context_action_outcome_comparison",
            "interpretation": "observational_association_not_causal_proof",
            "authority": "recommendation_only",
        }

    def propose_next_observations(self, limit: int = 3) -> list[dict]:
        self.sync()
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        candidates = []
        for (family, key, value, action), stats in self._context_action.items():
            total = stats[1]
            if total < MIN_RECOMMENDATION_SUPPORT * 2:
                candidates.append((total, family, key, value, action, stats))
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        return [
            {
                "task_family": family,
                "context_condition": {key: value},
                "action_to_measure": action,
                "observations": stats[1],
                "successes": stats[0],
                "reason": "reduce_uncertainty_in_under_sampled_context_action_pair",
                "request": "obtain_an_independent_measured_outcome_from_an_authorized_environment_adapter",
                "execution_authority": "none",
            }
            for _, family, key, value, action, stats in candidates[:limit]
        ]

    def hypothesis_proposals(self, limit: int = 3) -> list[dict]:
        """Generate falsifiable observational hypotheses, never factual promotions."""
        self.sync()
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        existing_labels = {
            label
            for item in self.kernel.all_records()
            for label in item.get("labels", [])
        }
        family_totals = self._family_totals

        proposals = []
        for (family, key, value), stats in sorted(self._context_total.items()):
            successes, total = stats
            if total < MIN_HYPOTHESIS_SUPPORT or family not in family_totals:
                continue
            base_successes, base_total = family_totals[family]
            if not base_total:
                continue
            base_rate = base_successes / base_total
            rate = successes / total
            gap = rate - base_rate
            if abs(gap) < MIN_HYPOTHESIS_GAP:
                continue
            fingerprint = hashlib.sha256(
                f"{family}|{key}|{value}".encode("utf-8")
            ).hexdigest()[:16]
            marker = "online_pattern_" + fingerprint
            if marker in existing_labels:
                continue
            refs = self._context_refs.get((family, key, value), [])
            if not refs:
                continue
            direction = "higher" if gap > 0 else "lower"
            content = (
                f"In task family '{family}', observations with {key}='{value}' show "
                f"a {direction} measured success rate ({successes}/{total} = {rate:.3f}) "
                f"than the current family baseline ({base_rate:.3f}). "
                "This is an observational association, not a causal conclusion."
            )
            proposals.append({
                "title": f"Test an observed context association in {family}",
                "content": content,
                "kind": "hypothesis",
                "labels": ["online_learning", "observational_association", marker],
                "source_refs": refs[:6],
                "evidence_refs": [],
                "validation_plan": (
                    "Pre-register a chronological holdout; compare matched contexts while "
                    "reporting action mix, sample counts, missing data, and counterexamples. "
                    "Do not infer causality from this observational association."
                ),
                "acceptance_criteria": (
                    "The association replicates on independent later observations with "
                    "reported uncertainty and no material action-mix confound; otherwise "
                    "retain or mark the hypothesis unsupported."
                ),
                "scope": "test_plan",
                "reversible": True,
                "provenance": {
                    "generator": "PECP_INCREMENTAL_EXPERIENCE_LEARNER",
                    "method": "context_conditioned_online_outcome_statistics",
                    "task_family": family,
                    "feature": key,
                    "value": value,
                    "observations": total,
                    "successes": successes,
                    "family_baseline": round(base_rate, 4),
                    "observed_rate": round(rate, 4),
                    "difference": round(gap, 4),
                    "epistemic_status": "unverified_observational_hypothesis",
                },
            })
            existing_labels.add(marker)
            if len(proposals) >= limit:
                break
        return proposals

    def report(self) -> dict:
        self.sync()
        families: dict[str, dict] = {}
        for (family, action), stats in sorted(self._global.items()):
            row = families.setdefault(family, {"scored_episodes": 0, "actions": {}})
            row["scored_episodes"] += stats[1]
            row["actions"][action] = {
                "successes": stats[0],
                "observations": stats[1],
                "success_rate": round(stats[0] / stats[1], 4) if stats[1] else None,
            }
        drift = []
        for family in sorted(families):
            for signal in self._drift_signals(family):
                drift.append({"task_family": family, **signal})
        return {
            "learning_mode": "incremental_event_sourced_updates",
            "model_weight_retraining_required": False,
            "episodes_seen": self._episodes,
            "scored_episodes": self._scored,
            "task_families": families,
            "probabilistic_prediction_count": self._brier_count,
            "brier_score": (
                round(self._brier_sum / self._brier_count, 6)
                if self._brier_count else None
            ),
            "context_buckets_retained": len(self._context_total),
            "context_buckets_skipped_at_memory_bound": self._truncated_contexts,
            "context_action_buckets_skipped_at_memory_bound": self._truncated_context_actions,
            "actions_skipped_at_memory_bound": self._truncated_actions,
            "task_families_skipped_at_memory_bound": self._truncated_families,
            "drift_signals": drift,
            "epistemic_boundary": (
                "Observational success associations are not causal effects; recommendations "
                "are advisory and require independent environment outcomes."
            ),
            "journal_cursor": self._last_seq,
        }
