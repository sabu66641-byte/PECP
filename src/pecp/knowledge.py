"""Small local knowledge store with explicit candidate promotion.

The store separates newly observed information from trusted retrieval. It is a
reference scaffold, not a replacement for a production database or source
verification system.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable
from uuid import uuid4

from .governance import PolicyGate


@dataclass(frozen=True)
class KnowledgeItem:
    item_id: str
    content: str
    source: str
    confidence: float
    created_at: str
    labels: tuple[str, ...] = ()
    status: str = "candidate"


class KnowledgeBase:
    """Append-oriented JSON store; only approved items are returned by retrieve."""

    def __init__(self, path: str | Path, gate: PolicyGate) -> None:
        self.path = Path(path)
        self.gate = gate
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def _read_all(self) -> list[dict]:
        rows: list[dict] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def _append(self, row: dict) -> None:
        # A single-process reference implementation. Production deployments
        # need transactional storage, access controls, and concurrency handling.
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def add_candidate(
        self,
        content: str,
        *,
        source: str,
        confidence: float,
        labels: Iterable[str] = (),
    ) -> KnowledgeItem:
        if not content.strip():
            raise ValueError("content must not be empty")
        item = KnowledgeItem(
            item_id=str(uuid4()),
            content=content,
            source=source,
            confidence=confidence,
            created_at=datetime.now(timezone.utc).isoformat(),
            labels=tuple(sorted(set(labels))),
        )
        self._append(asdict(item))
        return item

    def promote(self, item_id: str) -> PolicyDecision:
        rows = self._read_all()
        target = next((row for row in rows if row["item_id"] == item_id), None)
        if target is None:
            raise KeyError(item_id)
        if target["status"] != "candidate":
            return PolicyDecision(False, ("item_not_candidate",))

        decision = self.gate.evaluate(
            source=target["source"],
            confidence=target["confidence"],
            labels=target.get("labels", ()),
        )
        if decision.approved:
            promoted = dict(target)
            promoted["status"] = "trusted"
            promoted["promoted_at"] = datetime.now(timezone.utc).isoformat()
            self._append(promoted)
        return decision

    def retrieve(self, query: str = "") -> list[KnowledgeItem]:
        """Return latest trusted versions only; simple substring matching."""
        latest: dict[str, dict] = {}
        for row in self._read_all():
            latest[row["item_id"]] = row
        needle = query.casefold().strip()
        results = []
        for row in latest.values():
            if row["status"] != "trusted":
                continue
            if needle and needle not in row["content"].casefold():
                continue
            results.append(KnowledgeItem(**{
                key: row[key]
                for key in ("item_id", "content", "source", "confidence", "created_at", "labels", "status")
            }))
        return results
