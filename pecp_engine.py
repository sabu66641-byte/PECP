"""One bounded PECP cycle: P.A.E.M. proposes; independent P.U.C.M. gates."""
from __future__ import annotations
import argparse, json, os, sys, urllib.error, urllib.request
from datetime import datetime, timezone
from memory_kernel import MemoryKernel

MAX_PROPOSALS = 3
class ProviderError(RuntimeError): pass

def call_model(messages):
    key = os.getenv("PECP_API_KEY", "").strip()
    model = os.getenv("PECP_MODEL", "").strip()
    base = os.getenv("PECP_API_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if not key or not model: raise ProviderError("missing_PECP_API_KEY_or_PECP_MODEL")
    if not base.startswith("https://"): raise ProviderError("PECP_API_BASE_URL_must_use_https")
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0.2, "max_tokens": 1800}).encode()
    req = urllib.request.Request(base + "/chat/completions", data=payload,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=int(os.getenv("PECP_TIMEOUT_SECONDS", "45"))) as res:
            data = json.loads(res.read(2_000_000).decode())
    except urllib.error.HTTPError as e: raise ProviderError(f"provider_http_{e.code}") from e
    except (urllib.error.URLError, TimeoutError, ValueError) as e: raise ProviderError("provider_request_failed") from e
    try: text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e: raise ProviderError("invalid_provider_response_schema") from e
    if isinstance(text, list): text = "\n".join(str(x.get("text", "")) for x in text if isinstance(x, dict))
    if not isinstance(text, str) or not text.strip(): raise ProviderError("empty_provider_response")
    return text.strip()

def parse_json(text):
    text = text.strip()
    if text.startswith(chr(96) * 3): text = text.split("\n", 1)[-1].removesuffix(chr(96) * 3).strip()
    try: obj = json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b <= a: raise ProviderError("model_must_return_json")
        obj = json.loads(text[a:b+1])
    if not isinstance(obj, dict): raise ProviderError("model_json_root_must_be_object")
    return obj

def run_once(memory_path, offline=False, max_proposals=2):
    kernel = MemoryKernel(memory_path)
    result = {"status": "no_op", "proposals_received": 0, "queued": 0, "needs_verification": 0, "rejected": 0, "quarantined": 0}
    if offline or not os.getenv("PECP_API_KEY", "").strip():
        result["reason"] = "offline_or_api_key_not_configured"; result["journal"] = kernel.verify_journal(); return result
    memory = [{k: x.get(k) for k in ("candidate_id", "status", "level", "title", "content")} for x in kernel.retrieve(include_queue=True, limit=20)]
    system = (
        "You are P.A.E.M., PECP's proposal and learning layer. Propose small, falsifiable, reversible improvements or hypotheses for model-independent continuous knowledge, experience and skill development. "
        "You do not approve your own outputs. Never change PECP policy, trust roots, authority, permissions, credentials, workflow files, executable code, or model weights. Do not execute code or invent evidence. Return JSON only: "
        '{"proposals":[{"title":str,"content":str,"kind":"hypothesis|improvement|fact|experience|skill","labels":[str],"source_refs":[str],"evidence_refs":[str],"claim":{"subject":str,"predicate":str,"object":str,"polarity":"positive|negative"}|null,"validation_plan":str,"acceptance_criteria":str,"scope":"knowledge|strategy_proposal|test_plan|retrieval_proposal","reversible":true,"support_memory_ids":[str]}]}. '
        f"Return at most {max_proposals} proposals."
    )
    user = "Current PECP memory (queued entries are not trusted facts):\n" + json.dumps(memory, ensure_ascii=False) + "\nAvoid duplicates; prefer measurable, testable proposals."
    obj = parse_json(call_model([{"role": "system", "content": system}, {"role": "user", "content": user}]))
    proposals = obj.get("proposals", [])
    if not isinstance(proposals, list): raise ProviderError("proposals_must_be_list")
    for proposal in proposals[:max_proposals]:
        if not isinstance(proposal, dict): result["rejected"] += 1; continue
        proposal["provenance"] = {"component": "PAEM", "model": os.getenv("PECP_MODEL", ""), "generated_at": datetime.now(timezone.utc).isoformat()}
        try:
            item = kernel.submit_candidate(proposal)
            decision = kernel.review_candidate(item["candidate_id"])
        except (ValueError, TypeError): result["rejected"] += 1; continue
        result["proposals_received"] += 1
        status = decision["status"]
        if status in {"queued", "needs_verification", "quarantined"}: result[status] += 1
        else: result["rejected"] += 1
    if result["queued"] >= 2: kernel.distill()
    kernel._append("engine_run", {k: v for k, v in result.items() if k != "status"}, "PECP_ENGINE")
    result["status"] = "completed"; result["journal"] = kernel.verify_journal()
    return result

def main():
    p = argparse.ArgumentParser(); p.add_argument("--once", action="store_true"); p.add_argument("--offline", action="store_true")
    p.add_argument("--memory", default=os.getenv("PECP_MEMORY_PATH", "data/pecp_memory.jsonl"))
    p.add_argument("--max-proposals", type=int, default=int(os.getenv("PECP_MAX_PROPOSALS_PER_RUN", "2")))
    a = p.parse_args()
    if not 1 <= a.max_proposals <= MAX_PROPOSALS: p.error("max-proposals must be between 1 and 3")
    try: output = run_once(a.memory, a.offline, a.max_proposals)
    except (ProviderError, OSError, ValueError) as e:
        print(json.dumps({"status": "failed", "error": str(e)})); return 1
    print(json.dumps(output, ensure_ascii=False, indent=2)); return 0

if __name__ == "__main__": sys.exit(main())
