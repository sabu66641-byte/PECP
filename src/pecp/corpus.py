"""Rights-gated, line-streamed corpus reader for PECP native training.

Each JSONL record is an operator-reviewed rights assertion. This module does
not determine copyright status or download source material.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

from .native_model import NativeModelDocument


class NativeCorpusStream:
    """Read a reviewed JSONL corpus without loading all text into RAM.

    Required record fields:
      document_id, document_family, source_url, publisher, license_id,
      rights_basis, rights_reviewed, commercial_training_allowed, language,
      text, sha256.

    The split is assigned by document_family so related documents cannot be
    scattered between train/validation/test merely by changing document IDs.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        validation_percent: int = 10,
        test_percent: int = 5,
        max_line_bytes: int = 8_000_000,
        max_document_chars: int = 2_000_000,
    ) -> None:
        if not 1 <= validation_percent <= 30:
            raise ValueError("validation_percent_out_of_range")
        if not 1 <= test_percent <= 20 or validation_percent + test_percent >= 50:
            raise ValueError("test_percent_out_of_range")
        if max_line_bytes < 1024 or max_document_chars < 1:
            raise ValueError("corpus_stream_limits_invalid")
        self.path = Path(path)
        self.validation_percent = validation_percent
        self.test_percent = test_percent
        self.max_line_bytes = max_line_bytes
        self.max_document_chars = max_document_chars

    def _read_rows(self) -> Iterator[tuple[dict, str]]:
        if not self.path.is_file():
            raise FileNotFoundError("native_corpus_jsonl_not_found")
        with self.path.open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                if len(raw) > self.max_line_bytes:
                    raise ValueError(f"corpus_line_exceeds_limit:{line_number}")
                try:
                    row = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid_corpus_jsonl_record:{line_number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"corpus_record_must_be_object:{line_number}")
                yield row, str(line_number)

    def _validate(self, row: dict, line_number: str) -> NativeModelDocument:
        required = (
            "document_id", "document_family", "split_group_id", "source_url", "publisher",
            "license_id", "rights_basis", "language", "text", "sha256",
        )
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"corpus_provenance_fields_missing:{line_number}")
        if row.get("rights_reviewed") is not True:
            raise PermissionError(f"corpus_rights_not_reviewed:{line_number}")
        if row.get("commercial_training_allowed") is not True:
            raise PermissionError(f"commercial_training_not_authorized:{line_number}")
        if row["language"] not in {"ja", "en"}:
            raise ValueError(f"unsupported_corpus_language:{line_number}")
        if not row["source_url"].startswith("https://"):
            raise ValueError(f"corpus_source_url_must_be_https:{line_number}")
        text = row["text"].strip()
        if not text or len(text) > self.max_document_chars:
            raise ValueError(f"corpus_document_text_size_invalid:{line_number}")
        digest = sha256(text.encode("utf-8")).hexdigest()
        if digest != row["sha256"].lower():
            raise ValueError(f"corpus_content_sha256_mismatch:{line_number}")
        # The curator must put same-source-family and near-duplicate documents
        # into one split_group_id. This prevents leakage across all three splits.
        split_group = row["split_group_id"].strip()
        bucket = int(sha256(split_group.encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < self.test_percent:
            split = "test"
        elif bucket < self.test_percent + self.validation_percent:
            split = "validation"
        else:
            split = "train"
        return NativeModelDocument(
            document_id=row["document_id"].strip(),
            source=(
                f"{row['publisher'].strip()} | {row['source_url'].strip()} | "
                f"{row['license_id'].strip()} | {row['rights_basis'].strip()} | "
                f"family={row['document_family'].strip()} | group={split_group} | "
                f"language={row['language']}"
            )[:500],
            text=text,
            split=split,
        )

    def iter_documents(self, split: str | None = None) -> Iterator[NativeModelDocument]:
        if split not in {None, "train", "validation", "test"}:
            raise ValueError("unknown_corpus_split")
        for row, line_number in self._read_rows():
            document = self._validate(row, line_number)
            if split is None or document.split == split:
                yield document

    def documents(self, split: str | None = None) -> list[NativeModelDocument]:
        """Compatibility helper; prefer iter_documents for large corpora."""
        return list(self.iter_documents(split))

    def report(self) -> dict:
        counts: Counter[str] = Counter()
        chars: Counter[str] = Counter()
        languages: Counter[str] = Counter()
        for row, line_number in self._read_rows():
            document = self._validate(row, line_number)
            counts[document.split] += 1
            chars[document.split] += len(document.text)
            languages[row["language"]] += 1
        return {
            "status": "rights_gated_stream",
            "path": str(self.path),
            "documents": sum(counts.values()),
            "split_documents": dict(counts),
            "split_characters": dict(chars),
            "language_documents": dict(languages),
            "split_strategy": "stable_curated_split_group_hash",
            "split_grouping_must_cover_source_families_and_near_duplicates": True,
            "validation_percent": self.validation_percent,
            "test_percent": self.test_percent,
            "commercial_training_permission_required": True,
            "raw_text_loaded_all_at_once": False,
        }
