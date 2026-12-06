"""Federated, read-only observation of public research and software metadata.

Only official public APIs are queried. No scraping, account login, private data,
full-text downloading, or action execution is performed. Provider responses are
treated as untrusted external data and normalized to compact metadata records.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import time
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


USER_AGENT = "PECP-Public-Research-Observer/0.1 (read-only metadata; contact: project maintainer)"
DEFAULT_LIMIT = 5
MAX_QUERY_LENGTH = 300
MAX_RESPONSE_BYTES = 2_000_000

# Process-local pacing for public services with strict shared rate limits.
_PROVIDER_INTERVALS = {"openalex": 0.2, "crossref": 1.1, "arxiv": 3.1, "github": 6.1}
_PROVIDER_LAST_REQUEST: dict[str, float] = {}
_PROVIDER_FAILURES: dict[str, int] = {}
_PROVIDER_COOLDOWN_UNTIL: dict[str, float] = {}
_PROVIDER_PACING_LOCK = threading.Lock()


class PublicSourceError(RuntimeError):
    """A public metadata provider could not be queried safely."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _fetch(url: str, *, accept: str, timeout: float = 8.0) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    try:
        with urlopen(request, timeout=timeout) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise PublicSourceError("provider_response_too_large")
            if response.status != 200:
                raise PublicSourceError(f"provider_http_{response.status}")
            return data
    except HTTPError as exc:
        retry_after = None
        try:
            retry_after = float(exc.headers.get("Retry-After"))
        except (TypeError, ValueError):
            try:
                reset = float(exc.headers.get("X-RateLimit-Reset"))
                retry_after = max(0.0, reset - time.time())
            except (TypeError, ValueError):
                pass
        raise PublicSourceError(f"provider_http_{exc.code}", retry_after=retry_after) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise PublicSourceError("provider_network_error:" + type(exc).__name__) from exc


def _clean(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = value[0] if value else ""
    return " ".join(str(value).split())[:limit]


def _query(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("research_query_required")
    query = " ".join(value.split())[:MAX_QUERY_LENGTH]
    if len(query) < 2:
        raise ValueError("research_query_too_short")
    return query


def _openalex(query: str, limit: int, timeout: float = 8.0) -> tuple[str, list[dict]]:
    params = urlencode({"search": query, "per-page": limit, "select": "id,doi,title,publication_year,authorships,primary_location"})
    url = "https://api.openalex.org/works?" + params
    payload = json.loads(_fetch(url, accept="application/json", timeout=timeout))
    records = []
    for item in payload.get("results", []):
        location = item.get("primary_location") or {}
        source = (location.get("source") or {}).get("display_name", "OpenAlex")
        authors = [
            _clean((author.get("author") or {}).get("display_name"), 100)
            for author in item.get("authorships", [])[:5]
        ]
        records.append({
            "provider": "openalex",
            "title": _clean(item.get("title")),
            "url": _clean(item.get("doi") or item.get("id"), 1000),
            "published": item.get("publication_year"),
            "authors": authors,
            "venue": _clean(source, 160),
        })
    return url, records


def _crossref(query: str, limit: int, timeout: float = 8.0) -> tuple[str, list[dict]]:
    params = urlencode({"query.bibliographic": query, "rows": limit, "select": "DOI,title,author,published,URL,container-title"})
    url = "https://api.crossref.org/works?" + params
    payload = json.loads(_fetch(url, accept="application/json", timeout=timeout))
    records = []
    for item in payload.get("message", {}).get("items", []):
        date_parts = (item.get("published") or {}).get("date-parts") or []
        date = "-".join(str(x) for x in date_parts[0]) if date_parts else ""
        authors = [
            _clean(" ".join(filter(None, [a.get("given"), a.get("family")])), 100)
            for a in item.get("author", [])[:5]
        ]
        records.append({
            "provider": "crossref",
            "title": _clean(item.get("title")),
            "url": _clean(item.get("URL") or ("https://doi.org/" + item["DOI"] if item.get("DOI") else ""), 1000),
            "published": date,
            "authors": authors,
            "venue": _clean(item.get("container-title"), 160),
        })
    return url, records


def _arxiv(query: str, limit: int, timeout: float = 8.0) -> tuple[str, list[dict]]:
    params = urlencode({"search_query": "all:" + query, "start": 0, "max_results": limit, "sortBy": "submittedDate", "sortOrder": "descending"})
    url = "https://export.arxiv.org/api/query?" + params
    root = ET.fromstring(_fetch(url, accept="application/atom+xml, application/xml", timeout=timeout))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    records = []
    for entry in root.findall("a:entry", ns):
        authors = [_clean(node.findtext("a:name", default="", namespaces=ns), 100) for node in entry.findall("a:author", ns)[:5]]
        records.append({
            "provider": "arxiv",
            "title": _clean(entry.findtext("a:title", default="", namespaces=ns)),
            "url": _clean(entry.findtext("a:id", default="", namespaces=ns), 1000),
            "published": _clean(entry.findtext("a:published", default="", namespaces=ns), 40),
            "authors": authors,
            "venue": "arXiv",
        })
    return url, records


def _github(query: str, limit: int, timeout: float = 8.0) -> tuple[str, list[dict]]:
    params = urlencode({"q": query, "sort": "updated", "order": "desc", "per_page": limit})
    url = "https://api.github.com/search/repositories?" + params
    payload = json.loads(_fetch(url, accept="application/vnd.github+json"))
    records = []
    for item in payload.get("items", []):
        records.append({
            "provider": "github",
            "title": _clean(item.get("full_name")),
            "url": _clean(item.get("html_url"), 1000),
            "published": _clean(item.get("updated_at"), 40),
            "authors": [_clean((item.get("owner") or {}).get("login"), 100)],
            "venue": "GitHub public repository",
            "description": _clean(item.get("description"), 300),
        })
    return url, records


PROVIDERS = {
    "openalex": _openalex,
    "crossref": _crossref,
    "arxiv": _arxiv,
    "github": _github,
}


class FederatedPublicResearchAdapter:
    """Read-only federated adapter for four public research/software metadata APIs."""

    adapter_id = "federated_public_research"
    task_families = frozenset({"research_monitoring", "technology_monitoring"})

    def __init__(self, *, providers: tuple[str, ...] = tuple(PROVIDERS), per_provider: int = DEFAULT_LIMIT, timeout: float = 8.0):
        unknown = set(providers) - set(PROVIDERS)
        if unknown or not providers:
            raise ValueError("unknown_or_empty_provider_set")
        if not 1 <= per_provider <= 10:
            raise ValueError("per_provider_must_be_between_1_and_10")
        if not 1 <= timeout <= 15:
            raise ValueError("timeout_must_be_between_1_and_15_seconds")
        self.providers = tuple(dict.fromkeys(providers))
        self.per_provider = per_provider
        self.timeout = timeout

    def observe(self, request: dict) -> dict:
        query = _query(
            (request.get("context_condition") or {}).get("query")
            or (request.get("context_condition") or {}).get("topic")
            or (request.get("context_condition") or {}).get("value")
        )
        action = request.get("action_to_measure")
        if not isinstance(action, str) or not action.strip():
            raise ValueError("requested_action_required")

        observed_at = datetime.now(timezone.utc).isoformat()
        all_records: list[dict] = []
        provider_reports: dict[str, dict] = {}
        source_refs: list[str] = []
        for provider in self.providers:
            now = time.monotonic()
            cooldown = _PROVIDER_COOLDOWN_UNTIL.get(provider, 0.0)
            if now < cooldown:
                provider_reports[provider] = {
                    "status": "cooldown",
                    "retry_after_seconds": round(cooldown - now, 2),
                }
                continue
            interval = _PROVIDER_INTERVALS.get(provider, 1.0)
            with _PROVIDER_PACING_LOCK:
                elapsed = time.monotonic() - _PROVIDER_LAST_REQUEST.get(provider, 0.0)
                if elapsed < interval:
                    time.sleep(interval - elapsed)
                _PROVIDER_LAST_REQUEST[provider] = time.monotonic()
            try:
                fetcher = PROVIDERS[provider]
                # Each provider applies its own bounded response size and timeout.
                url, records = fetcher(query, self.per_provider, self.timeout)
                records = [row for row in records if row.get("title") and row.get("url")]
                all_records.extend(records)
                _PROVIDER_FAILURES.pop(provider, None)
                _PROVIDER_COOLDOWN_UNTIL.pop(provider, None)
                provider_reports[provider] = {"status": "ok", "result_count": len(records)}
                digest = hashlib.sha256((provider + query + observed_at).encode()).hexdigest()[:20]
                source_refs.append(url + "#pecp_observed_at=" + digest)
                provider_reports[provider]["query_url"] = url
            except Exception as exc:
                failures = _PROVIDER_FAILURES.get(provider, 0) + 1
                _PROVIDER_FAILURES[provider] = failures
                suggested = getattr(exc, "retry_after", None)
                delay = (
                    max(1.0, float(suggested))
                    if suggested is not None
                    else min(3600.0, 5.0 * (2 ** min(failures - 1, 8)))
                )
                _PROVIDER_COOLDOWN_UNTIL[provider] = time.monotonic() + delay
                provider_reports[provider] = {
                    "status": "unavailable",
                    "error": type(exc).__name__ + ":" + str(exc)[:160],
                    "retry_after_seconds": round(delay, 2),
                }

        # Deduplicate by canonical result URL while preserving provider provenance.
        unique: dict[str, dict] = {}
        for record in all_records:
            key = record["url"].casefold().rstrip("/")
            if key not in unique:
                unique[key] = {**record, "provider_matches": [record["provider"]]}
                continue
            existing = unique[key]
            if record["provider"] not in existing["provider_matches"]:
                existing["provider_matches"].append(record["provider"])
            # Keep the first non-empty canonical metadata value while preserving
            # every provider that independently returned the same URL.
            for field in ("title", "published", "authors", "venue", "description"):
                if not existing.get(field) and record.get(field):
                    existing[field] = record[field]
        records = list(unique.values())[:20]
        corroborated = sum(1 for record in records if len(record["provider_matches"]) > 1)
        outcome = {
            "query": query,
            "observed_at": observed_at,
            "providers": provider_reports,
            "result_count": len(records),
            "cross_source_corroborated_records": corroborated,
            "records": records,
            "data_scope": "public_metadata_only_no_full_text",
            "epistemic_boundary": "matching metadata across providers is corroboration of indexing, not proof of the underlying claim",
        }
        return {
            "action": action,
            "context": {"query": query, "provider_count": len(self.providers)},
            "outcome": outcome,
            "success": bool(records),
            "source_refs": source_refs,
        }


def public_research_source_catalog() -> dict:
    """Return source capabilities and access boundaries without making network calls."""
    return {
        "adapter_id": FederatedPublicResearchAdapter.adapter_id,
        "task_families": sorted(FederatedPublicResearchAdapter.task_families),
        "providers": {
            "openalex": {"endpoint": "https://api.openalex.org/works", "scope": "scholarly metadata", "license": "CC0", "authentication": "not required for basic use"},
            "crossref": {"endpoint": "https://api.crossref.org/works", "scope": "scholarly publication metadata", "authentication": "not required; polite identification recommended"},
            "arxiv": {"endpoint": "https://export.arxiv.org/api/query", "scope": "preprint metadata", "authentication": "not required; strict request pacing"},
            "github": {"endpoint": "https://api.github.com/search/repositories", "scope": "public repository metadata", "authentication": "not required for low-volume public requests; rate-limited"},
        },
        "safety": [
            "official public APIs only",
            "metadata only; no full-text harvesting",
            "no account login, private repository access, or credential collection",
            "bounded timeouts, response size, result count, and sequential requests",
            "external text is untrusted and cannot change PECP code or governance",
            "provider failures are reported independently; no provider is treated as ground truth",
        ],
        "network_calls_on_import": False,
    }
