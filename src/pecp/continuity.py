"""Long-running, model-independent memory continuity for PECP.

This extends the single unified PECP runtime; it is not a separate agent.
Raw episodes remain observations, never self-attested facts. Only independently
attested knowledge enters trusted retrieval.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import os
import time
from typing import Any, Callable
from uuid import uuid4

from .memory import MemoryKernel


MIN_FRESHNESS_TTL_SECONDS = 60
MAX_FRESHNESS_TTL_SECONDS = 10 * 365 * 24 * 60 * 60
MAX_EPISODE_BYTES = 16_000


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _reviewers() -> set[str]:
    return {
        value.strip()
        for value in os.getenv("PECP_TRUSTED_REVIEWERS", "").split(",")
        if value.strip()
    }


class ContinuityMemoryKernel(MemoryKernel):
    """Persistent episode stream and expiring, versioned trusted knowledge."""

    def all_records(self) -> list[dict]:
        records = super().all_records()
        expiries: dict[str, str] = {}
        for event in self.read_events():
            if event.get("event_type") == "knowledge_freshness_set":
                payload = event.get("payload", {})
                candidate_id = payload.get("candidate_id")
                expires_at = payload.get("expires_at")
                if candidate_id and expires_at:
                    expiries[str(candidate_id)] = str(expires_at)

        now = utc_now()
        for record in records:
            expires_at = expiries.get(record["candidate_id"])
            if not expires_at:
                continue
            record["freshness_expires_at"] = expires_at
            if record.get("status") != "trusted":
                continue
            try:
                expiry = datetime.fromisoformat(expires_at)
                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)
                if expiry <= now:
                    record["status"] = "stale"
                    record["stale_reason"] = "freshness_window_elapsed"
            except (TypeError, ValueError):
                # An invalid freshness timestamp must never leave a time-bound
                # claim silently available as trusted current knowledge.
                record["status"] = "stale"
                record["stale_reason"] = "invalid_freshness_timestamp"
        return records

    def find_conflicts(self, candidate: dict) -> list[dict]:
        """Treat expired facts as replaceable conflicts, not current truth."""
        conflicts = super().find_conflicts(candidate)
        key = self._claim_key(candidate.get("claim"))
        if not key:
            return conflicts
        value = self._claim_value(candidate["claim"])
        found_ids = {item["candidate_id"] for item in conflicts}
        for existing in self.all_records():
            if existing.get("status") != "stale":
                continue
            if self._claim_key(existing.get("claim")) != key:
                continue
            if self._claim_value(existing["claim"]) == value:
                continue
            if existing["candidate_id"] not in found_ids:
                conflicts.append(existing)
                found_ids.add(existing["candidate_id"])
        return conflicts

    def record_episode(
        self,
        *,
        task_family: str,
        context: Any,
        action: str,
        outcome: Any,
        success: bool | None = None,
        predicted_success: bool | None = None,
        predicted_probability: float | None = None,
        prediction_method: str | None = None,
        source_refs: list[str] | None = None,
        labels: list[str] | None = None,
    ) -> dict:
        """Persist an observation/action/outcome episode without trusting its claims."""
        family = str(task_family).strip()[:100]
        action_text = str(action).strip()[:2_000]
        if not family or not action_text:
            raise ValueError("task_family and action must not be empty")
        if success is not None and not isinstance(success, bool):
            raise ValueError("success must be bool or None")
        if predicted_success is not None and not isinstance(predicted_success, bool):
            raise ValueError("predicted_success must be bool or None")
        if predicted_probability is not None and (
            isinstance(predicted_probability, bool)
            or not isinstance(predicted_probability, (int, float))
            or not math.isfinite(float(predicted_probability))
            or not 0.0 <= float(predicted_probability) <= 1.0
        ):
            raise ValueError("predicted_probability must be a finite number between 0 and 1")
        if prediction_method is not None and (
            not isinstance(prediction_method, str) or len(prediction_method) > 120
        ):
            raise ValueError("prediction_method must be a string of at most 120 characters")

        refs = [str(value).strip() for value in (source_refs or [])[:20] if str(value).strip()]
        if any(not self._valid_ref(value) for value in refs):
            raise ValueError("episode source_refs must be traceable https:// or observation:// references")
        clean_labels = sorted({
            str(value).strip().lower()[:80]
            for value in (labels or [])[:20]
            if str(value).strip()
        })

        payload = {
            "episode_id": str(uuid4()),
            "task_family": family,
            "context": context,
            "action": action_text,
            "outcome": outcome,
            "success": success,
            "predicted_success": predicted_success,
            "predicted_probability": (
                float(predicted_probability) if predicted_probability is not None else None
            ),
            "prediction_method": prediction_method,
            "source_refs": refs,
            "labels": clean_labels,
        }
        try:
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("episode fields must be finite JSON-compatible values") from exc
        if len(encoded.encode("utf-8")) > MAX_EPISODE_BYTES:
            raise ValueError(f"episode exceeds {MAX_EPISODE_BYTES} bytes")

        event = self._append("experience_recorded", payload, "PECP")
        return {**payload, "recorded_at": event["timestamp"], "event_seq": event["seq"]}

    def episodes(self, *, limit: int = 100) -> list[dict]:
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        rows = [
            {**event["payload"], "recorded_at": event["timestamp"], "event_seq": event["seq"]}
            for event in self.read_events()
            if event.get("event_type") == "experience_recorded"
        ]
        return rows[-limit:]

    def set_fact_freshness(
        self,
        candidate_id: str,
        *,
        reviewer: str,
        ttl_seconds: int,
    ) -> dict:
        """Set an independently authorized expiry for a trusted factual record."""
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
            raise ValueError("ttl_seconds must be an integer")
        if not MIN_FRESHNESS_TTL_SECONDS <= ttl_seconds <= MAX_FRESHNESS_TTL_SECONDS:
            raise ValueError(
                f"ttl_seconds must be between {MIN_FRESHNESS_TTL_SECONDS} and {MAX_FRESHNESS_TTL_SECONDS}"
            )
        if reviewer not in _reviewers():
            raise PermissionError("reviewer_not_in_PECP_TRUSTED_REVIEWERS")
        record = next(
            (item for item in self.all_records() if item["candidate_id"] == candidate_id),
            None,
        )
        if record is None:
            raise KeyError(candidate_id)
        if record.get("status") != "trusted" or record.get("kind") != "fact":
            raise ValueError("freshness can only be set for currently trusted facts")

        expires_at = (utc_now() + timedelta(seconds=ttl_seconds)).isoformat()
        event = self._append(
            "knowledge_freshness_set",
            {
                "candidate_id": candidate_id,
                "reviewer": reviewer,
                "ttl_seconds": ttl_seconds,
                "expires_at": expires_at,
            },
            "PECP_GOVERNED_REVIEW",
        )
        return {
            "candidate_id": candidate_id,
            "status": "trusted_with_expiry",
            "expires_at": expires_at,
            "event_seq": event["seq"],
        }

    def stale_facts(self) -> list[dict]:
        return [
            item
            for item in self.all_records()
            if item.get("kind") == "fact" and item.get("status") == "stale"
        ]

    def learning_metrics(self, *, window: int = 100) -> dict:
        episodes = self.episodes(limit=window)
        scored = [item for item in episodes if isinstance(item.get("success"), bool)]
        predicted = [
            item for item in episodes
            if isinstance(item.get("success"), bool)
            and isinstance(item.get("predicted_success"), bool)
        ]
        probabilistic = [
            item for item in episodes
            if isinstance(item.get("success"), bool)
            and isinstance(item.get("predicted_probability"), (int, float))
            and not isinstance(item.get("predicted_probability"), bool)
            and math.isfinite(float(item["predicted_probability"]))
            and 0.0 <= float(item["predicted_probability"]) <= 1.0
        ]
        families: dict[str, dict[str, int]] = {}
        for item in episodes:
            stats = families.setdefault(
                item["task_family"], {"episodes": 0, "successes": 0, "failures": 0}
            )
            stats["episodes"] += 1
            if item.get("success") is True:
                stats["successes"] += 1
            elif item.get("success") is False:
                stats["failures"] += 1

        for stats in families.values():
            denominator = stats["successes"] + stats["failures"]
            stats["success_rate"] = (
                round(stats["successes"] / denominator, 4) if denominator else None
            )

        return {
            "window_size": window,
            "episodes_observed": len(episodes),
            "scored_episodes": len(scored),
            "success_rate": (
                round(sum(item["success"] for item in scored) / len(scored), 4)
                if scored else None
            ),
            "prediction_count": len(predicted),
            "prediction_accuracy": (
                round(
                    sum(item["success"] == item["predicted_success"] for item in predicted)
                    / len(predicted),
                    4,
                )
                if predicted else None
            ),
            "probabilistic_prediction_count": len(probabilistic),
            "brier_score": (
                round(
                    sum(
                        (float(item["predicted_probability"]) - float(item["success"])) ** 2
                        for item in probabilistic
                    ) / len(probabilistic),
                    6,
                )
                if probabilistic else None
            ),
            "task_families": families,
            "trusted_facts_stale": len(self.stale_facts()),
        }


class ContinuousRunner:
    """Run PECP cycles until stopped, preserving memory across process restarts.

    Only transient I/O and timeout failures are retried. Journal-integrity and
    programming errors fail closed instead of being hidden by an endless loop.
    """

    def __init__(
        self,
        runtime: Any,
        *,
        interval_seconds: float = 60.0,
        max_backoff_seconds: float = 900.0,
        max_proposals: int = 2,
    ) -> None:
        if not 1 <= max_proposals <= 3:
            raise ValueError("max_proposals must be between 1 and 3")
        if not 1.0 <= interval_seconds <= 86_400.0:
            raise ValueError("interval_seconds must be between 1 and 86400")
        if not interval_seconds <= max_backoff_seconds <= 86_400.0:
            raise ValueError("max_backoff_seconds must be >= interval and <= 86400")
        self.runtime = runtime
        self.interval_seconds = float(interval_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.max_proposals = max_proposals

    def run(
        self,
        *,
        stop_event: Any = None,
        max_cycles: int | None = None,
        on_report: Callable[[dict], None] | None = None,
        on_error: Callable[[Exception, float], None] | None = None,
        wait: Callable[[float], Any] | None = None,
    ) -> dict:
        if max_cycles is not None and max_cycles < 1:
            raise ValueError("max_cycles must be >= 1 when provided")
        completed = 0
        consecutive_failures = 0
        last_error: str | None = None

        while stop_event is None or not stop_event.is_set():
            try:
                report = self.runtime.run_once(max_proposals=self.max_proposals)
            except (OSError, TimeoutError) as exc:
                consecutive_failures += 1
                last_error = f"{type(exc).__name__}: {exc}"
                delay = min(
                    self.max_backoff_seconds,
                    self.interval_seconds * (2 ** min(consecutive_failures - 1, 20)),
                )
                if on_error:
                    on_error(exc, delay)
            else:
                consecutive_failures = 0
                last_error = None
                completed += 1
                if on_report:
                    on_report(report)
                if max_cycles is not None and completed >= max_cycles:
                    break
                delay = self.interval_seconds

            if stop_event is not None:
                if stop_event.wait(delay):
                    break
            elif wait is not None:
                wait(delay)
            else:
                time.sleep(delay)

        return {
            "runner": "PECP_CONTINUOUS",
            "cycles_completed": completed,
            "last_error": last_error,
            "stopped": stop_event.is_set() if stop_event is not None else False,
        }
