"""Experience-to-skill learning with leakage-resistant held-out evaluation.

Learned skills are bounded action-selection policies, never generated code.
They are recommendations for an authorized environment adapter to evaluate;
they are not automatically executed or promoted into trusted factual memory.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from typing import Any


MIN_TRAIN_EPISODES = 6
MIN_HOLDOUT_EPISODES = 3
MIN_RULE_SUPPORT = 3
MIN_RULE_PRECISION = 0.80
MIN_POLICY_ACCURACY = 0.70
MIN_IMPROVEMENT = 0.10
EXCLUDED_FEATURE_KEYS = {
    "id", "uuid", "nonce", "timestamp", "created_at", "recorded_at",
    "request_id", "case_id", "episode_id", "trace_id", "session_id",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _features(context: Any) -> dict[str, str]:
    """Extract bounded, stable categorical features from a task context."""
    result: dict[str, str] = {}

    def visit(value: Any, prefix: str, depth: int) -> None:
        if depth > 3 or len(result) >= 40:
            return
        if isinstance(value, dict):
            for key in sorted(value, key=lambda item: str(item)):
                name = str(key).strip().casefold()
                if not name or name in EXCLUDED_FEATURE_KEYS or name.endswith("_id"):
                    continue
                visit(value[key], f"{prefix}.{name}" if prefix else name, depth + 1)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            if value is None:
                return
            if isinstance(value, float) and not math.isfinite(value):
                return
            text = str(value).strip().casefold()
            if text and len(text) <= 120:
                result[prefix] = text

    visit(context, "", 0)
    return result


class SkillLearner:
    """Mine recurring context/action patterns and validate them on future episodes."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    @staticmethod
    def _valid_episode(item: dict) -> bool:
        return (
            isinstance(item.get("context"), dict)
            and isinstance(item.get("action"), str)
            and bool(item["action"].strip())
            and isinstance(item.get("success"), bool)
            and isinstance(item.get("source_refs"), list)
            and bool(item["source_refs"])
        )

    @staticmethod
    def _majority_action(training: list[dict]) -> str | None:
        successful = Counter(
            item["action"].strip()
            for item in training
            if item.get("success") is True
        )
        if not successful:
            return None
        return sorted(successful.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]

    def _summarize_patterns(self, training: list[dict]) -> list[dict]:
        buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for episode in training:
            for key, value in _features(episode["context"]).items():
                buckets[(key, value)].append(episode)

        patterns = []
        for (key, value), rows in buckets.items():
            successes = [item for item in rows if item.get("success") is True]
            failures = [item for item in rows if item.get("success") is False]
            scored = len(successes) + len(failures)
            if scored < MIN_RULE_SUPPORT:
                continue
            rate = len(successes) / scored
            actions = Counter(item["action"].strip() for item in successes)
            patterns.append({
                "feature": key,
                "value": value,
                "observations": scored,
                "successes": len(successes),
                "failures": len(failures),
                "success_rate": round(rate, 4),
                "most_common_successful_action": (
                    sorted(actions.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
                    if actions else None
                ),
                "pattern_type": (
                    "reliable_success_condition" if rate >= MIN_RULE_PRECISION
                    else "recurring_failure_condition" if rate <= 0.40
                    else "mixed_or_unresolved"
                ),
            })
        patterns.sort(key=lambda item: (
            item["success_rate"], -item["observations"], item["feature"], item["value"]
        ))
        return patterns[:50]

    def _mine_rules(self, training: list[dict]) -> list[dict]:
        buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for episode in training:
            if episode.get("success") is not True:
                continue
            for key, value in _features(episode["context"]).items():
                buckets[(key, value)].append(episode)

        rules = []
        for (key, value), successful_rows in buckets.items():
            actions = Counter(item["action"].strip() for item in successful_rows)
            action, support = sorted(actions.items(), key=lambda pair: (-pair[1], pair[0]))[0]
            all_matching = [
                item for item in training
                if _features(item["context"]).get(key) == value
            ]
            precision = support / max(1, len(all_matching))
            if support < MIN_RULE_SUPPORT or precision < MIN_RULE_PRECISION:
                continue
            rules.append({
                "feature": key,
                "value": value,
                "action": action,
                "support": support,
                "matching_observations": len(all_matching),
                "precision": round(precision, 4),
            })
        rules.sort(key=lambda rule: (
            -rule["precision"], -rule["support"], rule["feature"], rule["value"]
        ))
        return rules[:100]

    @staticmethod
    def _predict(rules: list[dict], context: dict, fallback: str | None) -> tuple[str | None, str]:
        features = _features(context)
        matches = [
            rule for rule in rules
            if features.get(rule["feature"]) == rule["value"]
        ]
        if matches:
            selected = matches[0]
            return selected["action"], "learned_rule"
        return fallback, "baseline_fallback" if fallback is not None else "no_policy"

    def latest_skills(self) -> dict[str, dict]:
        latest: dict[str, dict] = {}
        for event in self.kernel.read_events():
            event_type = event.get("event_type")
            policy = event.get("payload", {})
            family = policy.get("task_family")
            if not family:
                continue
            family = str(family)
            if event_type == "skill_policy_validated":
                latest[family] = policy
            elif event_type == "skill_policy_suspended":
                current = latest.get(family)
                if current and current.get("skill_id") == policy.get("skill_id"):
                    latest.pop(family, None)
        return latest

    def recommend(self, task_family: str, context: dict) -> dict:
        policy = self.latest_skills().get(str(task_family))
        if not policy:
            return {"status": "no_validated_skill", "action": None}
        action, source = self._predict(
            policy.get("rules", []), context, policy.get("baseline_action")
        )
        return {
            "status": "recommendation" if action is not None else "no_matching_rule",
            "action": action,
            "source": source,
            "skill_id": policy["skill_id"],
            "evaluation": policy["evaluation"],
        }

    def _learn_family(self, family: str, episodes: list[dict]) -> dict:
        rows = [item for item in episodes if self._valid_episode(item)]
        rows.sort(key=lambda item: (item.get("event_seq", 0), item.get("recorded_at", "")))
        split = int(len(rows) * 0.70)
        training, holdout = rows[:split], rows[split:]
        if len(training) < MIN_TRAIN_EPISODES or len(holdout) < MIN_HOLDOUT_EPISODES:
            return {
                "task_family": family,
                "status": "insufficient_data",
                "training_episodes": len(training),
                "holdout_episodes": len(holdout),
                "required_training": MIN_TRAIN_EPISODES,
                "required_holdout": MIN_HOLDOUT_EPISODES,
            }

        patterns = self._summarize_patterns(training)
        if not all(
            isinstance(item.get("outcome"), dict)
            and isinstance(item["outcome"].get("expected_action"), str)
            and item["outcome"]["expected_action"].strip()
            and isinstance(item["outcome"].get("expected_action_ref"), str)
            and item["outcome"]["expected_action_ref"] in item.get("source_refs", [])
            and self.kernel._valid_ref(item["outcome"]["expected_action_ref"])
            for item in holdout
        ):
            return {
                "task_family": family,
                "status": "unverifiable",
                "training_episodes": len(training),
                "holdout_episodes": len(holdout),
                "patterns_discovered": patterns,
                "reason": "holdout_requires_environment_supplied_expected_action",
            }

        rules = self._mine_rules(training)
        baseline = self._majority_action(training)
        existing = self.latest_skills().get(family)
        if baseline is not None and existing:
            old_correct = 0
            for episode in holdout:
                expected = episode["outcome"]["expected_action"].strip()
                old_prediction, _ = self._predict(
                    existing.get("rules", []),
                    episode["context"],
                    existing.get("baseline_action"),
                )
                old_correct += int(old_prediction == expected)
            old_accuracy = old_correct / len(holdout)
            current_baseline_accuracy = sum(
                baseline == item["outcome"]["expected_action"].strip()
                for item in holdout
            ) / len(holdout)
            if (
                old_accuracy < MIN_POLICY_ACCURACY
                or old_accuracy + MIN_IMPROVEMENT / 2 < current_baseline_accuracy
            ):
                self.kernel._append(
                    "skill_policy_suspended",
                    {
                        "task_family": family,
                        "skill_id": existing["skill_id"],
                        "reason": "held_out_performance_regression",
                        "recent_holdout_accuracy": round(old_accuracy, 4),
                        "current_baseline_accuracy": round(current_baseline_accuracy, 4),
                        "holdout_episode_ids": [item.get("episode_id") for item in holdout],
                    },
                    "PECP_GOVERNED_LEARNING",
                )
                existing = None

        if not rules or baseline is None:
            return {
                "task_family": family,
                "status": "no_reliable_pattern",
                "training_episodes": len(training),
                "holdout_episodes": len(holdout),
                "patterns_discovered": patterns,
                "rules_discovered": len(rules),
            }

        baseline_correct = 0
        learned_correct = 0
        learned_rule_correct = 0
        learned_rule_covered = 0
        for episode in holdout:
            expected = episode["outcome"]["expected_action"].strip()
            baseline_correct += int(baseline == expected)
            prediction, source = self._predict(rules, episode["context"], baseline)
            learned_correct += int(prediction == expected)
            if source == "learned_rule":
                learned_rule_covered += 1
                learned_rule_correct += int(prediction == expected)

        count = len(holdout)
        baseline_accuracy = baseline_correct / count
        learned_accuracy = learned_correct / count
        rule_coverage = learned_rule_covered / count
        improvement = learned_accuracy - baseline_accuracy
        evaluation = {
            "method": "chronological_70_30_holdout",
            "training_episodes": len(training),
            "holdout_episodes": count,
            "baseline_accuracy": round(baseline_accuracy, 4),
            "learned_policy_accuracy": round(learned_accuracy, 4),
            "absolute_improvement": round(improvement, 4),
            "learned_rule_coverage": round(rule_coverage, 4),
            "learned_rule_accuracy_when_covered": (
                round(learned_rule_correct / learned_rule_covered, 4)
                if learned_rule_covered else None
            ),
            "ground_truth": "environment_supplied_expected_action",
            "expected_action_used_for_training": False,
        }
        if (
            learned_accuracy < MIN_POLICY_ACCURACY
            or improvement < MIN_IMPROVEMENT
            or learned_rule_covered == 0
        ):
            return {
                "task_family": family,
                "status": "not_improved",
                "rules_discovered": len(rules),
                "patterns_discovered": patterns,
                "evaluation": evaluation,
            }

        policy_core = {
            "task_family": family,
            "rules": rules,
            "baseline_action": baseline,
            "evaluation": evaluation,
        }
        skill_id = _fingerprint(policy_core)[:24]
        policy = {**policy_core, "skill_id": skill_id}
        existing = self.latest_skills().get(family)
        if existing and existing.get("skill_id") == skill_id:
            return {
                "task_family": family,
                "status": "already_learned",
                "skill_id": skill_id,
                "patterns_discovered": patterns,
                "evaluation": evaluation,
            }

        self.kernel._append(
            "skill_policy_validated",
            {
                **policy,
                "source_episode_ids": [item.get("episode_id") for item in training],
                "holdout_episode_ids": [item.get("episode_id") for item in holdout],
                "execution_authority": "recommendation_only",
                "validation": "internal_held_out_benchmark",
                "patterns_discovered": patterns,
            },
            "PECP_GOVERNED_LEARNING",
        )
        return {
            "task_family": family,
            "status": "skill_learned",
            "skill_id": skill_id,
            "rules_discovered": len(rules),
            "patterns_discovered": patterns,
            "evaluation": evaluation,
        }

    def learn(self) -> dict:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for episode in self.kernel.episodes(limit=10_000):
            grouped[str(episode["task_family"])].append(episode)
        results = [self._learn_family(family, rows) for family, rows in sorted(grouped.items())]
        return {
            "task_families_evaluated": len(results),
            "skills_learned": sum(item["status"] == "skill_learned" for item in results),
            "results": results,
            "validated_skill_count": len(self.latest_skills()),
        }
