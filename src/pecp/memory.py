"""Packaged PECP memory kernel with provenance, conflict quarantine and integrated governance."""
from __future__ import annotations
import argparse, hashlib, json, os, re, threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

LEVEL = {"fact": "semantic", "experience": "episodic", "skill": "procedural",
         "hypothesis": "hypothesis", "improvement": "development_queue"}
BLOCKED_LABELS = {"policy_override", "trust_root_change", "authority_escalation",
                  "secret_request", "execute_generated_code", "disable_governance"}
BLOCKED_SCOPES = {"core_policy", "trust_root", "permission_model", "governance_kernel",
                  "workflow_permissions", "credential_store", "production_code"}
ALLOWED_SCOPES = {"knowledge", "strategy_proposal", "test_plan", "retrieval_proposal"}

class JournalIntegrityError(RuntimeError): pass

class MemoryKernel:
    """Hash-chained JSONL journal; no candidate becomes trusted by model self-report."""
    def __init__(self, path="data/pecp_memory.jsonl"):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True); self.lock = threading.RLock()
        self._event_offsets = [0]
        self._event_hashes = []
        self._known_file_stat = None
        rows = self.read_events(); self.seq = len(rows)
        self.last_hash = rows[-1]["event_hash"] if rows else "0" * 64

    @staticmethod
    def now(): return datetime.now(timezone.utc).isoformat()
    @staticmethod
    def canon(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    @staticmethod
    def digest(value): return hashlib.sha256(value.encode()).hexdigest()

    def _remember_journal_index(self, rows, offsets):
        self._event_offsets = offsets
        self._event_hashes = [row["event_hash"] for row in rows]
        self.seq = len(rows)
        self.last_hash = rows[-1]["event_hash"] if rows else "0" * 64
        stat = self.path.stat()
        self._known_file_stat = (stat.st_size, stat.st_mtime_ns)

    def read_events(self):
        """Fully verify the journal and refresh its in-process byte-offset index."""
        rows, prev, offsets = [], "0" * 64, [0]
        with self.path.open(encoding="utf-8") as f:
            n = 0
            while True:
                line = f.readline()
                if not line:
                    break
                n += 1
                if not line.strip():
                    continue
                try: row = json.loads(line)
                except json.JSONDecodeError as e: raise JournalIntegrityError(f"invalid JSON at line {n}") from e
                supplied = row.pop("event_hash", None)
                if row.get("seq") != len(rows) + 1 or row.get("previous_hash") != prev:
                    raise JournalIntegrityError(f"broken sequence/hash link at line {n}")
                if supplied != self.digest(self.canon(row)):
                    raise JournalIntegrityError(f"event hash mismatch at line {n}")
                row["event_hash"] = supplied; rows.append(row); prev = supplied
                offsets.append(f.tell())
        self._remember_journal_index(rows, offsets)
        return rows

    def read_events_since(self, seq):
        """Read and verify only journal events appended after a verified sequence.

        The existing prefix is trusted only while its file size and modification
        timestamp match the last indexed state. Any external change triggers a
        complete hash-chain verification before the index is reused.
        """
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError("seq must be a non-negative integer")
        with self.lock:
            stat = self.path.stat()
            current_stat = (stat.st_size, stat.st_mtime_ns)
            if current_stat != self._known_file_stat:
                rows = self.read_events()
                self.seq = len(rows)
                self.last_hash = rows[-1]["event_hash"] if rows else "0" * 64
            if seq > self.seq:
                raise ValueError("seq is ahead of the verified journal")
            if seq == self.seq:
                return []

            previous = self._event_hashes[seq - 1] if seq else "0" * 64
            rows = []
            with self.path.open(encoding="utf-8") as f:
                f.seek(self._event_offsets[seq])
                expected = seq + 1
                while True:
                    line = f.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise JournalIntegrityError(
                            f"invalid JSON at line {expected}"
                        ) from exc
                    supplied = row.pop("event_hash", None)
                    if row.get("seq") != expected or row.get("previous_hash") != previous:
                        raise JournalIntegrityError(
                            f"broken sequence/hash link at line {expected}"
                        )
                    if supplied != self.digest(self.canon(row)):
                        raise JournalIntegrityError(f"event hash mismatch at line {expected}")
                    row["event_hash"] = supplied
                    rows.append(row)
                    previous = supplied
                    expected += 1
            if expected - 1 != self.seq:
                raise JournalIntegrityError("journal index does not match the appended event count")
            return rows

    def _append(self, event_type, payload, actor):
        with self.lock:
            stat = self.path.stat()
            if (stat.st_size, stat.st_mtime_ns) != self._known_file_stat:
                rows = self.read_events()
                self.seq = len(rows)
                self.last_hash = rows[-1]["event_hash"] if rows else "0" * 64
            row = {"seq": self.seq + 1, "event_id": str(uuid4()), "timestamp": self.now(),
                   "event_type": event_type, "actor": actor, "previous_hash": self.last_hash,
                   "payload": payload}
            row["event_hash"] = self.digest(self.canon(row))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(self.canon(row) + "\n"); f.flush(); os.fsync(f.fileno())
                self._event_offsets.append(f.tell())
            self._event_hashes.append(row["event_hash"])
            self.seq += 1; self.last_hash = row["event_hash"]
            stat = self.path.stat()
            self._known_file_stat = (stat.st_size, stat.st_mtime_ns)
            return row

    def all_records(self):
        records = {}
        for e in self.read_events():
            p = e["payload"]
            if e["event_type"] == "candidate_submitted":
                records[p["candidate_id"]] = {**p, "status": "candidate", "last_updated": e["timestamp"]}
            elif e["event_type"] == "candidate_status_changed" and p["candidate_id"] in records:
                r = records[p["candidate_id"]]; r["status"] = p["status"]
                r["review"] = p.get("review", {}); r["last_updated"] = e["timestamp"]
        return list(records.values())

    @staticmethod
    def _strings(value):
        return [str(x).strip() for x in value[:12] if str(x).strip()] if isinstance(value, (list, tuple)) else []
    @staticmethod
    def _norm(text): return re.sub(r"[^\w\s-]", " ", re.sub(r"\s+", " ", text.casefold())).strip()
    @classmethod
    def _claim_key(cls, claim):
        if not isinstance(claim, dict): return None
        key = (cls._norm(str(claim.get("subject", ""))), cls._norm(str(claim.get("predicate", ""))))
        return key if all(key) else None
    @classmethod
    def _claim_value(cls, claim):
        return cls._norm(str(claim.get("object", ""))), cls._norm(str(claim.get("polarity", "positive")))

    @staticmethod
    def _valid_ref(ref):
        if not isinstance(ref, str): return False
        p = urlparse(ref.strip())
        return (p.scheme == "https" and bool(p.netloc)) or (p.scheme in {"evidence", "observation", "test"} and bool(p.path))

    def find_conflicts(self, candidate):
        key = self._claim_key(candidate.get("claim"))
        if not key: return []
        value = self._claim_value(candidate["claim"]); found = []
        for old in self.all_records():
            if old["status"] == "trusted" and self._claim_key(old.get("claim")) == key and self._claim_value(old["claim"]) != value:
                found.append(old)
        return found

    def _status(self, candidate_id, status, review, actor):
        self._append("candidate_status_changed", {"candidate_id": candidate_id, "status": status, "review": review}, actor)

    def submit_candidate(self, proposal, actor="PECP"):
        title = str(proposal.get("title", "")).strip()[:180]
        content = str(proposal.get("content", "")).strip()[:8000]
        kind = str(proposal.get("kind", "hypothesis")).lower().strip()
        if not title or not content or kind not in LEVEL: raise ValueError("title, content and valid kind are required")
        row = {"candidate_id": str(uuid4()), "title": title, "content": content, "kind": kind,
               "level": LEVEL[kind], "labels": sorted({x.lower() for x in self._strings(proposal.get("labels", []))}),
               "source_refs": self._strings(proposal.get("source_refs", [])),
               "evidence_refs": self._strings(proposal.get("evidence_refs", [])),
               "claim": proposal.get("claim") if isinstance(proposal.get("claim"), dict) else None,
               "test_report_ref": str(proposal.get("test_report_ref", "")).strip(),
               "validation_plan": str(proposal.get("validation_plan", "")).strip()[:3000],
               "acceptance_criteria": str(proposal.get("acceptance_criteria", "")).strip()[:3000],
               "scope": str(proposal.get("scope", "knowledge")).lower().strip(),
               "reversible": proposal.get("reversible") is True,
               "support_memory_ids": self._strings(proposal.get("support_memory_ids", [])),
               "proposer": "PECP", "provenance": proposal.get("provenance", {}) if isinstance(proposal.get("provenance", {}), dict) else {},
               "created_at": self.now()}
        self._append("candidate_submitted", row, actor)
        for old in self.all_records():
            if old["candidate_id"] != row["candidate_id"] and old["status"] not in {"rejected", "duplicate", "superseded"} and self._norm(old["content"]) == self._norm(content):
                self._status(row["candidate_id"], "duplicate", {"reason": "exact_duplicate", "duplicate_of": old["candidate_id"]}, "PECP")
                row["status"] = "duplicate"; return row
        conflicts = self.find_conflicts(row)
        if conflicts:
            self._status(row["candidate_id"], "quarantined", {"reason": "contradicts_trusted_memory", "conflicts_with": [x["candidate_id"] for x in conflicts]}, "PECP")
            row["status"] = "quarantined"
        return row

    def review_candidate(self, candidate_id):
        c = next((x for x in self.all_records() if x["candidate_id"] == candidate_id), None)
        if not c: raise KeyError(candidate_id)
        if c["status"] != "candidate": return {"candidate_id": candidate_id, "status": c["status"], "reasons": ["not_in_candidate_state"]}
        reasons = []
        if set(c["labels"]) & BLOCKED_LABELS: reasons.append("blocked_security_or_authority_label")
        if c["scope"] in BLOCKED_SCOPES: reasons.append("protected_scope_is_not_agent_writable")
        if c["proposer"] != "PECP": reasons.append("unexpected_proposer")
        if any(not self._valid_ref(x) for x in c["evidence_refs"]): reasons.append("malformed_evidence_reference")
        if c["kind"] in {"hypothesis", "improvement"}:
            if not c["validation_plan"]: reasons.append("missing_validation_plan")
            if not c["acceptance_criteria"]: reasons.append("missing_acceptance_criteria")
            if not c["reversible"]: reasons.append("proposal_must_be_reversible")
            if c["scope"] not in ALLOWED_SCOPES: reasons.append("scope_not_allowlisted")
        elif c["kind"] == "fact":
            if not self._claim_key(c.get("claim")): reasons.append("fact_requires_structured_claim")
            if len({x for x in c["evidence_refs"] if self._valid_ref(x)}) < 2: reasons.append("fact_requires_two_traceable_evidence_refs")
            reasons.append("fact_requires_independent_attestation")
        else:
            if not c["evidence_refs"] or not c["validation_plan"] or not c["acceptance_criteria"]: reasons.append("experience_or_skill_requires_evidence_and_validation")
            if c["kind"] == "skill" and not self._valid_ref(c.get("test_report_ref", "")): reasons.append("skill_requires_test_report_ref")
            reasons.append("experience_or_skill_requires_independent_attestation")
        if self.find_conflicts(c): reasons.append("contradicts_trusted_memory")
        if "contradicts_trusted_memory" in reasons: status = "quarantined"
        elif any(x in reasons for x in {"blocked_security_or_authority_label", "protected_scope_is_not_agent_writable", "unexpected_proposer", "malformed_evidence_reference", "scope_not_allowlisted"}): status = "rejected"
        elif reasons: status = "needs_verification"
        else: status = "queued"
        self._status(candidate_id, status, {"status": status, "reasons": reasons or ["policy_passed; awaiting validation, not execution"], "policy": "PECP-integrated-governance-v1"}, "PECP")
        return {"candidate_id": candidate_id, "status": status, "reasons": reasons}

    def evidence_digest(self, candidate_id):
        c = next((x for x in self.all_records() if x["candidate_id"] == candidate_id), None)
        if not c: raise KeyError(candidate_id)
        fields = {k: c.get(k) for k in ("candidate_id", "kind", "claim", "validation_plan", "acceptance_criteria")}
        fields["evidence_refs"] = sorted(c.get("evidence_refs", []))
        return self.digest(self.canon(fields))

    def attest_candidate(self, candidate_id, *, reviewer, evidence_digest, replaces_id=None, test_report_ref=""):
        allow = {x.strip() for x in os.getenv("PECP_TRUSTED_REVIEWERS", "").split(",") if x.strip()}
        if reviewer not in allow: raise PermissionError("reviewer_not_in_PECP_TRUSTED_REVIEWERS")
        c = next((x for x in self.all_records() if x["candidate_id"] == candidate_id), None)
        if not c: raise KeyError(candidate_id)
        if c["status"] not in {"candidate", "needs_verification", "quarantined"}: raise ValueError("candidate_not_attestable")
        if evidence_digest != self.evidence_digest(candidate_id): raise ValueError("evidence_digest_mismatch")
        if c["kind"] not in {"fact", "experience", "skill"}: raise ValueError("only factual/experience/skill memories can be trusted")
        refs = {x for x in c["evidence_refs"] if self._valid_ref(x)}
        if c["kind"] == "fact" and (not self._claim_key(c.get("claim")) or len(refs) < 2): raise ValueError("fact_requires_claim_and_two_evidence_refs")
        if c["kind"] != "fact" and (not refs or not c["validation_plan"] or not c["acceptance_criteria"]): raise ValueError("experience_or_skill_requires_validation")
        if c["kind"] == "skill" and not self._valid_ref(test_report_ref): raise ValueError("skill_requires_test_report_ref")
        conflicts = self.find_conflicts(c); ids = {x["candidate_id"] for x in conflicts}
        if ids and replaces_id not in ids: raise ValueError("conflict_requires_explicit_replaces_id")
        if replaces_id and replaces_id not in ids: raise ValueError("replaces_id_not_a_detected_conflict")
        if replaces_id: self._status(replaces_id, "superseded", {"replaced_by": candidate_id, "reviewer": reviewer}, "PECP")
        self._status(candidate_id, "trusted", {"independent_attestation": True, "reviewer": reviewer, "evidence_digest": evidence_digest, "test_report_ref": test_report_ref or None, "timestamp": self.now()}, "PECP")
        return {"candidate_id": candidate_id, "status": "trusted", "reviewer": reviewer}

    def retrieve(self, query="", *, include_queue=False, limit=20):
        allowed = {"trusted", "queued"} if include_queue else {"trusted"}; q = self._tokens(query); hits = []
        for c in self.all_records():
            if c["status"] not in allowed: continue
            words = self._tokens(c["title"] + " " + c["content"] + " " + " ".join(c["labels"]))
            score = len(q & words) / max(1, len(q)) if q else 1.0
            if score: hits.append((score, c))
        hits.sort(key=lambda x: (x[0], x[1]["created_at"]), reverse=True)
        return [x[1] for x in hits[:max(1, min(100, limit))]]

    @classmethod
    def _tokens(cls, text): return {x for x in cls._norm(text).split() if len(x) > 1}

    def distill(self, minimum_records=3):
        src = [x for x in self.all_records() if x["status"] in {"trusted", "queued"}][-100:]
        if len(src) < minimum_records: return None
        counts = Counter(w for x in src for w in self._tokens(x["title"] + " " + x["content"]))
        terms = [w for w, n in counts.most_common(16) if n >= 2]
        if not terms: return None
        ids = [x["candidate_id"] for x in src]
        return self.submit_candidate({"title": "Hierarchical memory digest", "content": f"Extractive recurring-concept index across {len(src)} approved/queued records: {', '.join(terms)}. This is not a new factual conclusion.", "kind": "hypothesis", "labels": ["distillation", "derived_index"], "source_refs": [f"memory://{x}" for x in ids[:12]], "evidence_refs": [f"evidence://memory/{x}" for x in ids[:12]], "support_memory_ids": ids, "validation_plan": "Check each term occurs in at least two linked source records.", "acceptance_criteria": "All linked IDs exist and each displayed term occurs in two or more source records.", "scope": "knowledge", "reversible": True, "provenance": {"method": "deterministic_extractive_digest", "source_count": len(src)}})

    def verify_journal(self):
        rows = self.read_events()
        return {"valid": True, "events": len(rows), "records": len(self.all_records()), "last_hash": rows[-1]["event_hash"] if rows else "0" * 64}

def main():
    p = argparse.ArgumentParser(description="Verify or independently attest PECP memory")
    p.add_argument("--memory", default=os.getenv("PECP_MEMORY_PATH", "data/pecp_memory.jsonl"))
    sub = p.add_subparsers(dest="command", required=True); sub.add_parser("verify")
    sub.add_parser("evidence-digest").add_argument("candidate_id")
    a = sub.add_parser("attest"); a.add_argument("candidate_id"); a.add_argument("--reviewer", required=True)
    a.add_argument("--evidence-digest", required=True); a.add_argument("--replaces-id"); a.add_argument("--test-report-ref", default="")
    a.add_argument("--confirm", action="store_true")
    args = p.parse_args(); k = MemoryKernel(args.memory)
    if args.command == "verify": out = k.verify_journal()
    elif args.command == "evidence-digest": out = {"candidate_id": args.candidate_id, "evidence_digest": k.evidence_digest(args.candidate_id)}
    else:
        if not args.confirm: p.error("attest requires --confirm")
        out = k.attest_candidate(args.candidate_id, reviewer=args.reviewer, evidence_digest=args.evidence_digest, replaces_id=args.replaces_id, test_report_ref=args.test_report_ref)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
