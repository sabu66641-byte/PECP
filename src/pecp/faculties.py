"""Integrated six-faculty cognitive core for PECP.

This module provides bounded, inspectable capabilities rather than claiming
human-equivalent cognition. It uses deterministic symbolic operations, explicit
uncertainty, provenance-aware memory retrieval, and governed hypothesis
generation. Affective values are appraisals, not evidence of felt emotion;
self-model continuity is not evidence of phenomenal consciousness.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import re
from typing import Any

from .advanced import (
    ConceptTheoryEngine,
    FiniteConstraintSolver,
    HierarchicalMemory,
    LongContextManager,
    PersistentSelfModel,
    ProofKernel,
    StrategicController,
)


MAX_EXPRESSION_LENGTH = 512
MAX_AST_NODES = 160
MAX_LOGIC_VARIABLES = 10
MAX_PLAN_STEPS = 128
MAX_TEXT_LENGTH = 20_000


def _safe_text(value: Any, limit: int = MAX_TEXT_LENGTH) -> str:
    return str(value if value is not None else "").strip()[:limit]


def _tokens(text: str) -> list[str]:
    """Extract transparent lexical features; Japanese uses character bigrams."""
    normalized = _safe_text(text).casefold()
    latin = re.findall(r"[a-z0-9_]{2,}", normalized)
    japanese = re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", normalized)
    bigrams: list[str] = []
    for run in japanese:
        if len(run) == 1:
            bigrams.append(run)
        else:
            bigrams.extend(run[index:index + 2] for index in range(len(run) - 1))
    return latin + bigrams


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReasoningResult:
    status: str
    method: str
    result: Any = None
    explanation: str = ""
    details: dict | None = None


class ThoughtReasoning:
    """Symbolic calculation, propositional logic, inference and dependency planning."""

    _ARITHMETIC_OPERATORS = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
    }

    @staticmethod
    def _check_tree(root: ast.AST) -> None:
        nodes = list(ast.walk(root))
        if len(nodes) > MAX_AST_NODES:
            raise ValueError("expression_complexity_limit")
        if any(isinstance(node, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda,
                                 ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp,
                                 ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr))
               for node in nodes):
            raise ValueError("unsupported_expression_construct")

    @classmethod
    def _arithmetic_node(cls, node: ast.AST, variables: dict[str, int | float], depth: int = 0) -> int | float:
        if depth > 32:
            raise ValueError("expression_depth_limit")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = node.value
        elif isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError("unknown_variable:" + node.id)
            value = variables[node.id]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("non_numeric_variable:" + node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = cls._arithmetic_node(node.operand, variables, depth + 1)
            value = operand if isinstance(node.op, ast.UAdd) else -operand
        elif isinstance(node, ast.BinOp) and type(node.op) in cls._ARITHMETIC_OPERATORS:
            left = cls._arithmetic_node(node.left, variables, depth + 1)
            right = cls._arithmetic_node(node.right, variables, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent_limit")
            value = cls._ARITHMETIC_OPERATORS[type(node.op)](left, right)
        else:
            raise ValueError("unsupported_arithmetic_expression")
        if isinstance(value, (int, float)) and (not math.isfinite(float(value)) or abs(value) > 1e100):
            raise ValueError("numeric_range_limit")
        return value

    def calculate(self, expression: str, variables: dict[str, int | float] | None = None) -> dict:
        source = _safe_text(expression, MAX_EXPRESSION_LENGTH)
        if not source:
            return {"status": "invalid", "reason": "empty_expression"}
        try:
            tree = ast.parse(source, mode="eval")
            self._check_tree(tree)
            value = self._arithmetic_node(tree.body, variables or {})
            return {
                "status": "computed",
                "expression": source,
                "value": value,
                "exact_integer": isinstance(value, int),
                "method": "bounded_ast_arithmetic",
            }
        except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            return {"status": "unsupported_or_invalid", "expression": source, "reason": str(exc)}

    @staticmethod
    def _normalise_logic(expression: str) -> str:
        source = _safe_text(expression, MAX_EXPRESSION_LENGTH)
        replacements = {
            "¬": " not ",
            "~": " not ",
            "∧": " and ",
            "&&": " and ",
            "∨": " or ",
            "||": " or ",
            "→": " <= ",
            "⇒": " <= ",
            "↔": " == ",
            "⇔": " == ",
        }
        for old, new in replacements.items():
            source = source.replace(old, new)
        return source

    @classmethod
    def _logic_node(cls, node: ast.AST, values: dict[str, bool], depth: int = 0) -> bool:
        if depth > 32:
            raise ValueError("logic_depth_limit")
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError("unknown_variable:" + node.id)
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not cls._logic_node(node.operand, values, depth + 1)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            items = [cls._logic_node(item, values, depth + 1) for item in node.values]
            return all(items) if isinstance(node.op, ast.And) else any(items)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = cls._logic_node(node.left, values, depth + 1)
            right = cls._logic_node(node.comparators[0], values, depth + 1)
            if isinstance(node.ops[0], ast.Eq):
                return left == right
            if isinstance(node.ops[0], ast.NotEq):
                return left != right
            if isinstance(node.ops[0], ast.LtE):
                return (not left) or right
        raise ValueError("unsupported_propositional_construct")

    def truth_table(self, expression: str) -> dict:
        source = self._normalise_logic(expression)
        if not source:
            return {"status": "invalid", "reason": "empty_expression"}
        try:
            tree = ast.parse(source, mode="eval")
            self._check_tree(tree)
            allowed = (ast.Expression, ast.BoolOp, ast.UnaryOp, ast.Not, ast.And, ast.Or,
                       ast.Name, ast.Load, ast.Constant, ast.Compare, ast.Eq, ast.NotEq,
                       ast.LtE)
            if any(not isinstance(node, allowed) for node in ast.walk(tree)):
                raise ValueError("unsupported_logic_construct")
            names = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)})
            if len(names) > MAX_LOGIC_VARIABLES:
                raise ValueError("logic_variable_limit")
            rows = []
            for bits in itertools.product((False, True), repeat=len(names)):
                assignment = dict(zip(names, bits))
                rows.append({"assignment": assignment, "value": self._logic_node(tree.body, assignment)})
            outcomes = [row["value"] for row in rows]
            status = "tautology" if all(outcomes) else "contradiction" if not any(outcomes) else "contingent"
            counterexample = next((row["assignment"] for row in rows if not row["value"]), None)
            return {
                "status": "evaluated",
                "expression": _safe_text(expression, MAX_EXPRESSION_LENGTH),
                "classification": status,
                "variables": names,
                "rows": rows,
                "counterexample": counterexample,
                "method": "exhaustive_truth_table",
            }
        except (SyntaxError, TypeError, ValueError) as exc:
            return {"status": "unsupported_or_invalid", "reason": str(exc)}

    def infer(self, facts: list[str], rules: list[dict], *, max_steps: int = 100) -> dict:
        if not 1 <= max_steps <= 1_000:
            raise ValueError("max_steps must be between 1 and 1000")
        known = {str(item).strip() for item in facts if str(item).strip()}
        initial = set(known)
        normalized_rules = []
        for rule in rules[:500]:
            if not isinstance(rule, dict):
                continue
            premises = rule.get("if")
            conclusion = rule.get("then")
            if isinstance(premises, list) and premises and isinstance(conclusion, str) and conclusion.strip():
                normalized_rules.append((tuple(str(value).strip() for value in premises), conclusion.strip()))
        derived = []
        for _ in range(max_steps):
            changed = False
            for premises, conclusion in normalized_rules:
                if conclusion not in known and all(item in known for item in premises):
                    known.add(conclusion)
                    derived.append({"from": list(premises), "to": conclusion})
                    changed = True
                    if len(derived) >= max_steps:
                        break
            if not changed or len(derived) >= max_steps:
                break
        contradictions = []
        for item in sorted(known):
            if item.startswith("not ") and item[4:] in known:
                contradictions.append([item[4:], item])
            elif "not " + item in known:
                contradictions.append([item, "not " + item])
        return {
            "status": "contradiction_detected" if contradictions else "inferred",
            "initial_facts": sorted(initial),
            "derived_facts": derived,
            "all_facts": sorted(known),
            "contradictions": contradictions,
            "bounded_steps": len(derived),
        }

    def plan(self, steps: list[dict]) -> dict:
        if not isinstance(steps, list) or len(steps) > MAX_PLAN_STEPS:
            return {"status": "invalid", "reason": "plan_step_limit_or_type"}
        by_id: dict[str, dict] = {}
        order: dict[str, int] = {}
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                return {"status": "invalid", "reason": "step_must_be_object"}
            step_id = _safe_text(step.get("id"), 100)
            if not step_id or step_id in by_id:
                return {"status": "invalid", "reason": "missing_or_duplicate_step_id"}
            dependencies = step.get("depends_on", [])
            if not isinstance(dependencies, list):
                return {"status": "invalid", "reason": "depends_on_must_be_list"}
            by_id[step_id] = {**step, "depends_on": [str(item) for item in dependencies]}
            order[step_id] = index
        indegree = {step_id: 0 for step_id in by_id}
        children = {step_id: [] for step_id in by_id}
        for step_id, step in by_id.items():
            for dependency in step["depends_on"]:
                if dependency not in by_id:
                    return {"status": "invalid", "reason": "unknown_dependency:" + dependency}
                indegree[step_id] += 1
                children[dependency].append(step_id)
        ready = sorted((step_id for step_id, degree in indegree.items() if degree == 0), key=order.get)
        result = []
        while ready:
            current = ready.pop(0)
            result.append(by_id[current])
            for child in sorted(children[current], key=order.get):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort(key=order.get)
        if len(result) != len(by_id):
            return {"status": "blocked", "reason": "dependency_cycle_detected"}
        return {"status": "planned", "ordered_steps": result, "step_count": len(result)}


class UnderstandingReading:
    """Transparent text segmentation, context cues, abstraction and perspective hypotheses."""

    POSITIVE = ("嬉しい", "安心", "楽しい", "よかった", "好き", "希望", "happy", "glad", "relief", "hope")
    NEGATIVE = ("悲しい", "不安", "怖い", "苦しい", "怒り", "つらい", "sad", "anxious", "afraid", "angry")
    HIGH_AROUSAL = ("緊張", "興奮", "焦", "恐", "怒", "urgent", "excited", "afraid", "angry")

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [part.strip() for part in re.split(r"(?<=[.!?。！？])\s*|[\r\n]+", text) if part.strip()]

    def appraise_affect(self, text: str) -> dict:
        source = _safe_text(text).casefold()
        positive_hits = [word for word in self.POSITIVE if word.casefold() in source]
        negative_hits = [word for word in self.NEGATIVE if word.casefold() in source]
        arousal_hits = [word for word in self.HIGH_AROUSAL if word.casefold() in source]
        raw = len(positive_hits) - len(negative_hits)
        polarity = 0.5 if raw == 0 else min(1.0, max(0.0, 0.5 + 0.15 * raw))
        arousal = min(1.0, 0.25 + 0.2 * len(arousal_hits))
        hits = positive_hits + negative_hits
        return {
            "status": "weak_lexical_appraisal" if hits else "insufficient_signal",
            "estimated_valence": round(polarity, 3),
            "estimated_arousal": round(arousal, 3),
            "positive_cues": positive_hits,
            "negative_cues": negative_hits,
            "arousal_cues": arousal_hits,
            "confidence": round(min(0.55, 0.15 + 0.1 * len(hits)), 3) if hits else 0.0,
            "interpretation": "textual_signal_only_not_a_felt_emotion",
        }

    def understand(self, text: str, prior_context: str | None = None) -> dict:
        source = _safe_text(text)
        if not source:
            return {"status": "empty", "sentences": [], "summary": "", "key_terms": []}
        sentences = self._sentences(source)
        tokens = _tokens(source)
        counts = Counter(tokens)
        sentence_scores = []
        for index, sentence in enumerate(sentences):
            score = sum(min(counts[token], 4) for token in set(_tokens(sentence)))
            sentence_scores.append((score, index, sentence))
        selected = sorted(sentence_scores, key=lambda row: (-row[0], row[1]))[:3]
        selected_indices = sorted(row[1] for row in selected)
        summary = " ".join(sentences[index] for index in selected_indices)
        key_terms = [
            {"term": term, "frequency": count}
            for term, count in counts.most_common(20)
            if count >= 2
        ]
        context_link = bool(prior_context and any(
            token in set(_tokens(prior_context)) for token in set(tokens)
        ))
        question_markers = ("?", "？", "ですか", "でしょうか", "なぜ", "どうして")
        request_markers = ("してください", "してほしい", "お願いします", "please", "could you", "implement")
        intent = (
            "question" if any(marker in source.casefold() for marker in question_markers)
            else "request" if any(marker in source.casefold() for marker in request_markers)
            else "statement_or_unknown"
        )
        unresolved_references = [
            marker for marker in ("それ", "これ", "あれ", "彼", "彼女", "it", "they", "this", "that")
            if marker in source.casefold()
        ]
        abstraction = self.abstract(source)
        semantic_frame = LongContextManager.semantic_relations(source)
        current_terms = set(tokens)
        prior_terms = set(_tokens(prior_context or ""))
        overlap_count = len(current_terms & prior_terms)
        context_similarity = (
            overlap_count / math.sqrt(len(current_terms) * len(prior_terms))
            if current_terms and prior_terms else 0.0
        )
        contextual_summary = {
            "prior_context_available": bool(prior_context),
            "shared_term_count": overlap_count,
            "similarity": round(context_similarity, 4),
            "continuity_signal": "strong" if context_similarity >= 0.25 else "weak" if context_similarity > 0 else "not_detected",
        }
        return {
            "status": "analysed",
            "character_count": len(source),
            "sentence_count": len(sentences),
            "sentences": sentences,
            "extractive_summary": summary,
            "intent_hypothesis": intent,
            "key_terms": key_terms,
            "abstraction": abstraction,
            "prior_context_overlap_detected": context_link,
            "contextual_similarity": contextual_summary,
            "semantic_frame": semantic_frame,
            "ambiguity_report": {
                "unresolved_reference_count": len(unresolved_references),
                "unresolved_reference_cues": unresolved_references,
                "requires_clarification": bool(unresolved_references) and context_similarity < 0.15,
            },
            "unresolved_reference_cues": unresolved_references,
            "affect_appraisal": self.appraise_affect(source),
            "method": "bounded_contextual_discourse_and_lexical_analysis",
            "limitations": [
                "Lexical overlap is not full semantic understanding.",
                "Pronoun cues are detected but not reliably resolved.",
                "Affective labels are tentative text appraisals, not direct access to a person's feelings.",
            ],
        }

    @staticmethod
    def abstract(text: str) -> dict:
        tokens = _tokens(text)
        counts = Counter(tokens)
        repeated = [{"feature": term, "frequency": count} for term, count in counts.most_common(15) if count >= 2]
        sentences = UnderstandingReading._sentences(_safe_text(text))
        clusters = []
        for index, left in enumerate(sentences):
            left_terms = set(_tokens(left))
            for right in sentences[index + 1:]:
                overlap = sorted(left_terms.intersection(_tokens(right)))
                if overlap:
                    clusters.append({"shared_terms": overlap[:8], "sentence_pair": [left, right]})
                    if len(clusters) >= 10:
                        break
            if len(clusters) >= 10:
                break
        return {
            "repeated_features": repeated,
            "cross_sentence_links": clusters,
            "abstraction_basis": "repeated lexical features and shared terms",
        }


class KnowledgeMemory:
    """Recall trusted semantic facts, episodes and validated procedural policies."""

    def __init__(self, kernel: Any, skill_learner: Any) -> None:
        self.kernel = kernel
        self.skill_learner = skill_learner

    @staticmethod
    def _score(query_tokens: set[str], candidate: str) -> float:
        """Hybrid lexical relevance: cosine overlap plus query-term coverage."""
        candidate_tokens = set(_tokens(candidate))
        if not query_tokens or not candidate_tokens:
            return 0.0
        overlap = len(query_tokens.intersection(candidate_tokens))
        cosine = overlap / math.sqrt(len(query_tokens) * len(candidate_tokens))
        coverage = overlap / len(query_tokens)
        return round(0.55 * cosine + 0.45 * coverage, 8)

    def retrieve(self, query: str, *, limit: int = 8) -> dict:
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        terms = set(_tokens(query))
        candidates = []
        for item in self.kernel.retrieve(_safe_text(query, 1_000), limit=100):
            content = str(item.get("content", ""))
            labels = item.get("labels", [])
            score = self._score(terms, content + " " + " ".join(labels))
            if score > 0:
                candidates.append({
                    "memory_type": "trusted_semantic",
                    "content": content,
                    "source_refs": item.get("source_refs", item.get("evidence_refs", [])),
                    "confidence": item.get("confidence"),
                    "similarity": round(score, 4),
                })
        archived_ids = {
            event.get("payload", {}).get("episode_id")
            for event in self.kernel.read_events()
            if event.get("event_type") == "memory_episode_archived"
        }
        for episode in self.kernel.episodes(limit=500):
            if episode.get("episode_id") in archived_ids:
                continue
            rendered = json.dumps(episode.get("context", {}), ensure_ascii=False, sort_keys=True)
            rendered += " " + str(episode.get("task_family", "")) + " " + str(episode.get("action", ""))
            score = self._score(terms, rendered)
            if score > 0:
                candidates.append({
                    "memory_type": "episodic",
                    "task_family": episode.get("task_family"),
                    "context": episode.get("context"),
                    "action": episode.get("action"),
                    "outcome": episode.get("outcome"),
                    "success": episode.get("success"),
                    "source_refs": episode.get("source_refs", []),
                    "similarity": round(score, 4),
                })
        for event in self.kernel.read_events()[-2_000:]:
            event_type = event.get("event_type")
            payload = event.get("payload", {})
            if event_type not in {"concept_candidate_created", "theory_candidate_created"}:
                continue
            if event_type == "concept_candidate_created":
                rendered = " ".join(payload.get("components", [])) + " " + str(payload.get("definition_candidate", ""))
                memory_type = "candidate_concept"
                candidate_id = payload.get("concept_id")
            else:
                rendered = str(payload.get("hypothesis", "")) + " " + str(payload.get("prediction", ""))
                memory_type = "candidate_theory"
                candidate_id = payload.get("theory_id")
            score = self._score(terms, rendered)
            if score > 0:
                candidates.append({
                    "memory_type": memory_type,
                    "candidate_id": candidate_id,
                    "content": rendered[:600],
                    "status": payload.get("status", "unverified_candidate"),
                    "source_refs": payload.get("support_episode_ids", []),
                    "similarity": round(score, 4),
                    "trusted_fact": False,
                })
        for family, policy in self.skill_learner.latest_skills().items():
            rendered = family + " " + json.dumps(policy.get("rules", []), ensure_ascii=False)
            score = self._score(terms, rendered)
            if score > 0:
                candidates.append({
                    "memory_type": "validated_procedural",
                    "task_family": family,
                    "skill_id": policy.get("skill_id"),
                    "evaluation": policy.get("evaluation"),
                    "similarity": round(score, 4),
                })
        candidates.sort(key=lambda item: (-item["similarity"], item["memory_type"]))
        return {
            "query": _safe_text(query, 1_000),
            "results": candidates[:limit],
            "result_count": min(len(candidates), limit),
            "memory_sources": ["trusted_semantic", "episodic", "validated_procedural", "candidate_concept", "candidate_theory"],
            "candidate_knowledge_kept_untrusted": True,
            "untrusted_observations_promoted": False,
            "retrieval_method": "coverage_weighted_cosine_v2",
            "epistemic_rank_is_separate_from_relevance": True,
        }


class CreativeExpression:
    """Generate testable reframings and novel combinations, never factual claims."""

    TEMPLATES = (
        ("decomposition", "Decompose {a} into observable states, transitions and outcomes, then test each link."),
        ("analogy", "Explore whether {a} can be modelled using the structure of {b}; state where the analogy breaks."),
        ("inversion", "Reverse the assumed direction between {a} and {b}; derive a prediction that could disconfirm it."),
        ("combination", "Treat {a} and {b} as interacting constraints and test whether their combination explains {c}."),
    )

    def generate(self, prompt: str, understanding: dict, memories: dict, *, limit: int = 4) -> dict:
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        terms = [item["term"] for item in understanding.get("key_terms", [])]
        if not terms:
            terms = list(dict.fromkeys(_tokens(prompt)))
        memory_types = []
        for item in memories.get("results", []):
            memory_types.append(str(item.get("memory_type", "unknown")))
            if item.get("task_family"):
                terms.extend(_tokens(str(item["task_family"])))
            if item.get("memory_type") in {"candidate_concept", "candidate_theory"}:
                # Candidate memories inspire questions, but are not evidence.
                terms.extend(_tokens(str(item.get("content", ""))))
        unique = list(dict.fromkeys(term for term in terms if len(str(term)) >= 2))[:12]
        if not unique:
            return {
                "status": "insufficient_input",
                "ideas": [],
                "novelty_basis": "no usable input features",
                "factual_claims_added": 0,
            }

        pairs = list(itertools.combinations(unique, 2))
        if not pairs:
            pairs = [(unique[0], "independent_baseline")]
        count = min(limit, max(len(self.TEMPLATES), min(len(pairs), limit)))
        candidates = []
        seen = set()
        for index in range(count):
            left, right = pairs[index % len(pairs)]
            third = unique[(index + 2) % len(unique)] if len(unique) > 2 else "the observed outcome"
            label, pattern = self.TEMPLATES[index % len(self.TEMPLATES)]
            proposal = pattern.format(a=left, b=right, c=third)
            identity = _fingerprint({
                "prompt": prompt,
                "type": label,
                "terms": [left, right, third],
                "proposal": proposal,
            })[:20]
            if identity in seen:
                continue
            seen.add(identity)
            candidates.append({
                "idea_id": identity,
                "type": label,
                "proposal": proposal,
                "basis_terms": [left, right, third],
                "basis_status": "input_feature_combination_not_validated_semantics",
                "test": (
                    "Pre-register a measurable prediction, compare with a frozen baseline, "
                    "control plausible confounders, and search for a counterexample."
                ),
                "discriminating_test": {
                    "intervention": f"Change one measurable factor associated with '{left}' while holding '{right}' as constant as practical.",
                    "comparison": "Compare the intervention group with a matched baseline.",
                    "falsifier": "The predicted difference is absent, reverses, or is explained by a controlled confounder.",
                },
                "epistemic_status": "unverified_hypothesis",
                "alternative_explanations": [
                    "The observed association may be coincidental.",
                    "A hidden or unmeasured variable may explain the pattern.",
                    "The direction of influence may be reversed.",
                ],
                "falsification_protocol": [
                    "State the prediction and failure threshold before observing the result.",
                    "Use a frozen baseline and a held-out evaluation set.",
                    "Control plausible confounders and record exclusions.",
                    "Search for counterexamples and preserve failed predictions.",
                ],
                "source_memory_types": sorted(set(memory_types)),
            })
        return {
            "status": "generated" if candidates else "insufficient_input",
            "ideas": candidates[:limit],
            "candidate_diversity": {
                "unique_idea_count": len(candidates),
                "distinct_templates": len({item["type"] for item in candidates}),
                "pairwise_feature_combinations_available": len(pairs),
            },
            "novelty_basis": "diversified deterministic combinations; global novelty and explanatory value are not established",
            "factual_claims_added": 0,
            "promotion_policy": "Generated candidates remain unverified until independent evaluation.",
        }


class GovernanceMetacognition:
    """Estimate evidence coverage, uncertainty and mission-constrained decisions."""

    @staticmethod
    def estimate_confidence(
        *,
        evidence_refs: list[str] | None = None,
        independent_checks: int = 0,
        heldout_accuracy: float | None = None,
        sample_count: int = 0,
    ) -> dict:
        refs = list(dict.fromkeys(str(item).strip() for item in (evidence_refs or []) if str(item).strip()))
        traceable = [item for item in refs if item.startswith(("https://", "http://", "observation://"))]
        if independent_checks < 0 or sample_count < 0:
            raise ValueError("counts must be non-negative")
        if heldout_accuracy is not None and not 0.0 <= heldout_accuracy <= 1.0:
            raise ValueError("heldout_accuracy must be between 0 and 1")
        provenance_score = min(1.0, len(traceable) / 2)
        validation_score = min(1.0, independent_checks / 2)
        support_score = 1.0 - math.exp(-sample_count / 5) if sample_count else 0.0
        benchmark_score = heldout_accuracy if heldout_accuracy is not None else 0.0
        score = (
            0.20 * provenance_score +
            0.25 * validation_score +
            0.20 * support_score +
            0.35 * benchmark_score
        )
        calibrated = heldout_accuracy is not None and sample_count >= 10
        return {
            "evidence_coverage_score": round(score, 4),
            "uncertainty_score": round(1.0 - score, 4),
            "calibration_status": "benchmark_supported_but_domain_limited" if calibrated else "uncalibrated_heuristic",
            "traceable_reference_count": len(traceable),
            "independent_check_count": independent_checks,
            "sample_count": sample_count,
            "warning": "This is an evidence-coverage heuristic, not a probability that a statement is true.",
        }

    @staticmethod
    def decide(options: list[dict], *, minimum_score: float = 0.5) -> dict:
        if (
            isinstance(minimum_score, bool)
            or not isinstance(minimum_score, (int, float))
            or not math.isfinite(float(minimum_score))
            or not 0.0 <= float(minimum_score) <= 1.0
        ):
            raise ValueError("minimum_score must be between 0 and 1")
        minimum_score = float(minimum_score)
        evaluated = []
        for index, option in enumerate(options[:100]):
            if not isinstance(option, dict):
                continue
            violations = list(option.get("governance_violations", []))
            if violations:
                evaluated.append({"option": option, "status": "rejected", "reasons": violations})
                continue
            try:
                utility = float(option.get("utility", 0.0))
                risk = float(option.get("risk", 0.0))
                evidence = float(option.get("evidence", 0.0))
                reversible = bool(option.get("reversible", False))
            except (TypeError, ValueError, OverflowError):
                evaluated.append({"option": option, "status": "rejected", "reasons": ["invalid_score_range"]})
                continue
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (utility, risk, evidence)):
                evaluated.append({"option": option, "status": "rejected", "reasons": ["invalid_score_range"]})
                continue
            score = 0.45 * utility + 0.30 * evidence + 0.15 * float(reversible) - 0.35 * risk
            evaluated.append({
                "option": option,
                "status": "eligible" if score >= minimum_score else "deferred",
                "score": round(score, 4),
                "pareto_vector": [utility, evidence, float(reversible), 1.0 - risk],
                "reasons": [],
                "input_index": index,
            })
        eligible = [item for item in evaluated if item["status"] == "eligible"]

        def dominates(left: dict, right: dict) -> bool:
            a = left["pareto_vector"]
            b = right["pareto_vector"]
            return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

        frontier = [
            item for item in eligible
            if not any(other is not item and dominates(other, item) for other in eligible)
        ]
        frontier.sort(key=lambda item: (-item["score"], item["input_index"]))
        eligible.sort(key=lambda item: (-item["score"], str(item["option"].get("id", ""))))
        return {
            "status": "selected" if eligible else "deferred",
            "selected": eligible[0] if eligible else None,
            "evaluations": evaluated,
            "pareto_frontier": [
                {
                    "id": item["option"].get("id", f"option_{item['input_index']}"),
                    "score": item["score"],
                    "vector": item["pareto_vector"],
                }
                for item in frontier
            ],
            "selection_method": "weighted_utility_with_pareto_visibility",
            "hard_constraint_precedence": True,
            "tradeoff_policy": "Pareto-incomparable options remain visible; scalar score only selects the default candidate.",
        }


class SelfPerspective:
    """Persistent operational self-model and explicit affect/perspective estimates."""

    IDENTITY = "PECP"
    MISSION = "Continuously generate, evaluate, govern and integrate justified knowledge and capabilities."
    PRINCIPLES = (
        "P.A.E.M. and P.U.C.M. are integrated foundations of PECP, not nested agents.",
        "Emergence and governance operate as one inseparable cognitive cycle.",
        "Evidence and measured outcomes outrank self-reported confidence.",
        "Uncertainty and inability must be stated rather than concealed.",
    )

    def __init__(self, kernel: Any, skill_learner: Any) -> None:
        self.kernel = kernel
        self.skill_learner = skill_learner
        self.understanding = UnderstandingReading()

    def appraise_other_perspective(self, text: str) -> dict:
        appraisal = self.understanding.appraise_affect(text)
        appraisal["perspective_boundary"] = (
            "A tentative interpretation of textual cues; it cannot establish another person's actual internal state."
        )
        return appraisal

    def snapshot(self) -> dict:
        metrics = self.kernel.learning_metrics()
        skills = self.skill_learner.latest_skills()
        return {
            "identity": self.IDENTITY,
            "mission": self.MISSION,
            "principles": list(self.PRINCIPLES),
            "continuity": {
                "journal_integrity": self.kernel.verify_journal().get("valid", False),
                "journal_event_count": len(self.kernel.read_events()),
                "validated_skill_count": len(skills),
            },
            "capability_state": {
                "recorded_episodes": metrics["episodes_observed"],
                "measured_success_rate": metrics["success_rate"],
                "measured_prediction_accuracy": metrics["prediction_accuracy"],
                "domain_specificity": "Current skill policies are restricted to evaluated task families.",
            },
            "subjective_stance": {
                "basis": "mission-relative priorities and explicit governance constraints",
                "phenomenal_subjectivity": "not_established",
            },
            "affect_state": {
                "representation": "appraisal variables only",
                "felt_emotion_claimed": False,
            },
            "limitations": [
                "A persistent self-model is not proof of a conscious self.",
                "Affective appraisal is not evidence of felt emotion or empathy.",
                "Capability estimates remain limited by the available benchmarks and observations.",
            ],
        }


class CognitiveArchitecture:
    """PECP's unified six-faculty architecture; no external model is required."""

    FACULTIES = {
        "thought_reasoning": [
            "bounded arithmetic", "exact rational linear equation solving",
            "propositional truth tables", "independent proof checking", "bounded goal-directed proof synthesis", "forward inference",
            "dependency planning", "problem decomposition",
        ],
        "understanding_reading": [
            "text segmentation", "extractive summarization", "context similarity scoring",
            "semantic relation hypotheses", "salience-ranked coreference candidates", "ambiguity detection", "abstraction cues",
            "tentative perspective appraisal",
        ],
        "knowledge_memory": [
            "trusted semantic recall", "episodic recall", "validated procedural recall",
            "candidate concept/theory retrieval", "coverage-weighted hybrid retrieval", "provenance-aware retrieval",
            "event-sourced online outcome learning", "calibrated episodic prediction",
        ],
        "emergence_expression": [
            "testable reframings", "analogy proposals", "hypothesis combinations",
            "alternative explanations", "diversified combinatorial hypotheses", "discriminating falsification protocols", "structured expression",
            "uncertainty-driven observation agenda", "falsifiable experience-derived hypotheses",
        ],
        "governance_judgement": [
            "uncertainty estimation", "evidence coverage", "cross-faculty consistency audit",
            "bounded next-action selection", "Pareto frontier analysis", "hard-constraint decisions", "held-out performance awareness",
            "drift-aware recommendation abstention", "forecast calibration monitoring",
        ],
        "self_subjectivity": [
            "persistent operational identity", "six-faculty state continuity",
            "capability self-model", "persistent six-faculty regression assessment", "mission-relative stance", "bounded affect appraisal",
            "persistent experience-learning metrics",
        ],
    }

    def __init__(self, kernel: Any, skill_learner: Any, online_learner: Any | None = None) -> None:
        self.kernel = kernel
        self.skill_learner = skill_learner
        self.online_learner = online_learner
        self.reasoner = ThoughtReasoning()
        self.reader = UnderstandingReading()
        self.memory = KnowledgeMemory(kernel, skill_learner)
        self.creativity = CreativeExpression()
        self.governance = GovernanceMetacognition()
        self.self_model = SelfPerspective(kernel, skill_learner)
        self.proof_kernel = ProofKernel(self.reasoner)
        self.problem_solver = FiniteConstraintSolver()
        self.context_manager = LongContextManager(kernel)
        self.memory_hierarchy = HierarchicalMemory(kernel, skill_learner)
        self.concept_engine = ConceptTheoryEngine(kernel)
        self.strategic_controller = StrategicController(kernel)
        self.persistent_self = PersistentSelfModel(kernel)

    def refresh_learning_state(self) -> dict:
        """Persist measured online-learning state in PECP's operational self-model."""
        if self.online_learner is None:
            return {"status": "unavailable"}
        report = self.online_learner.report()
        agenda = self.online_learner.propose_next_observations(limit=3)
        summary = {
            "learning_mode": report.get("learning_mode", "unavailable"),
            "episodes_seen": report.get("episodes_seen", 0),
            "scored_episodes": report.get("scored_episodes", 0),
            "task_family_count": len(report.get("task_families", {})),
            "brier_score": report.get("brier_score"),
            "drift_signal_count": len(report.get("drift_signals", [])),
            "observation_agenda_count": len(agenda),
        }
        previous = self.persistent_self.latest()
        state = dict(previous.get("state", {}))
        faculty_state = dict(state.get("faculty_state", {}))
        if faculty_state.get("experience_learning") == summary:
            return {"status": "unchanged", "summary": summary}
        faculty_state["experience_learning"] = summary
        state["faculty_state"] = faculty_state
        uncertainty = dict(state.get("uncertainty_state", {}))
        uncertainty["forecast_drift_signal_count"] = summary["drift_signal_count"]
        uncertainty["active_observation_agenda_count"] = summary["observation_agenda_count"]
        state["uncertainty_state"] = uncertainty
        state.setdefault("current_focus", "measured_experience_learning")
        state.setdefault("current_objective", "improve_from_new_measured_experiences")
        state.setdefault("last_observation", {"type": "incremental_learning_update"})
        updated = self.persistent_self.update(state)
        return {
            "status": "updated",
            "self_model_version": updated["model"]["version"],
            "summary": summary,
        }

    def overview(self) -> dict:
        return {
            "architecture": "PECP_UNIFIED_SIX_FACULTIES",
            "faculties": {
                name: {"capabilities": list(capabilities), "status": "implemented_bounded"}
                for name, capabilities in self.FACULTIES.items()
            },
            "integration": (
                "all six faculties share one journal, the incremental experience learner, "
                "and a governed observation-feedback cycle"
            ),
            "not_claimed": [
                "general intelligence", "mathematical proof discovery beyond implemented formal procedures",
                "human-equivalent semantic understanding", "felt emotion", "phenomenal consciousness",
            ],
        }

    @staticmethod
    def _integrate_cycle(
        understanding: dict,
        reasoning: dict,
        recalled: dict,
        ideas: dict,
        concepts: dict,
        theories: dict,
        self_update: dict,
        online_learning: dict | None = None,
    ) -> dict:
        """Cross-check the six faculties and select bounded next actions."""
        actions = []
        if understanding.get("ambiguity_report", {}).get("requires_clarification"):
            actions.append({"action": "resolve_reference", "reason": "unresolved_reference_with_weak_context"})
        if reasoning.get("status") == "unsupported_or_invalid":
            actions.append({"action": "decompose_or_clarify_problem", "reason": "formal_task_was_not_supported"})
        if reasoning.get("status") == "computed":
            actions.append({"action": "distinguish_computation_from_proof", "reason": "numeric_result_is_not_a_general_proof"})
        if reasoning.get("status") == "proved" and not reasoning.get("verification", {}).get("valid", False):
            actions.append({"action": "reject_unverified_proof", "reason": "proof_certificate_not_independently_validated"})
        if not any(item.get("memory_type") == "trusted_semantic" for item in recalled.get("results", [])):
            actions.append({"action": "seek_independent_evidence", "reason": "no_relevant_trusted_semantic_memory"})
        if ideas.get("ideas") or concepts.get("concepts") or theories.get("theories"):
            actions.append({"action": "falsify_emergent_candidates", "reason": "generated_candidates_are_not_facts"})
        learning = online_learning or {}
        drift_signals = learning.get("drift_signals", [])
        observation_agenda = learning.get("observation_agenda", [])
        if drift_signals:
            actions.append({
                "action": "suspend_drifted_recommendations_and_investigate",
                "signal_count": len(drift_signals),
                "reason": "recent_outcomes_differ_materially_from_prior_outcomes",
            })
        if observation_agenda:
            actions.append({
                "action": "collect_independent_observations",
                "agenda_items": len(observation_agenda),
                "reason": "reduce_uncertainty_in_under_sampled_action_contexts",
            })
        consistency = self_update.get("consistency", {})
        if not consistency.get("consistent", False):
            actions.append({"action": "halt_state_promotion", "reason": "self_model_consistency_failure"})
        faculty_state = self_update.get("model", {}).get("state", {}).get("faculty_state", {})
        assessment = faculty_state.get("assessment", {}) if isinstance(faculty_state, dict) else {}
        scores = assessment.get("scores", {}) if isinstance(assessment, dict) else {}
        if isinstance(scores, dict) and scores:
            ranked = sorted(
                (
                    (name, value.get("score", 0.0))
                    for name, value in scores.items()
                    if isinstance(value, dict)
                ),
                key=lambda item: (item[1], item[0]),
            )
            if ranked:
                actions.append({
                    "action": "prioritize_measured_capability_gap",
                    "faculty": ranked[0][0],
                    "measured_probe_score": ranked[0][1],
                    "reason": "lowest_score_in_internal_regression_suite",
                })
        proof_verified = reasoning.get("status") == "proved" and reasoning.get("verification", {}).get("valid", False)
        equation_verified = reasoning.get("status") == "solved" and reasoning.get("certificate", {}).get("substitution_residual") == "0"
        faculty = {
            "thought_reasoning": "verified" if proof_verified or equation_verified else "bounded_or_unverified",
            "understanding_reading": understanding.get("status", "unknown"),
            "knowledge_memory": (
                "retrieved_or_incrementally_updated"
                if recalled.get("result_count", 0) or learning.get("scored_episodes", 0)
                else "no_relevant_recall_or_experience"
            ),
            "emergence_expression": (
                "candidate_or_observation_agenda_generated"
                if ideas.get("ideas") or concepts.get("concepts") or theories.get("theories") or observation_agenda
                else "no_candidate"
            ),
            "governance_judgement": (
                "drift_review_required" if drift_signals
                else "consistent" if consistency.get("consistent", False)
                else "review_required"
            ),
            "self_subjectivity": "functional_state_persisted" if self_update.get("model", {}).get("version") else "unavailable",
        }
        return {
            "architecture": "integrated_six_faculty_cycle",
            "faculty_status": faculty,
            "dependency_flow": [
                ["understanding_reading", "thought_reasoning"],
                ["knowledge_memory", "thought_reasoning"],
                ["thought_reasoning", "emergence_expression"],
                ["emergence_expression", "governance_judgement"],
                ["knowledge_memory", "governance_judgement"],
                ["governance_judgement", "self_subjectivity"],
                ["self_subjectivity", "understanding_reading"],
            ],
            "next_actions": actions[:8],
            "promotion_policy": "No generated hypothesis, concept, theory, or unverified proof is promoted to trusted knowledge.",
            "online_learning": {
                "mode": learning.get("learning_mode", "unavailable"),
                "scored_episodes": learning.get("scored_episodes", 0),
                "brier_score": learning.get("brier_score"),
                "drift_signal_count": len(drift_signals),
                "observation_agenda_count": len(observation_agenda),
            },
            "consciousness_status": "not_established",
        }

    def process(self, prompt: str, *, context: dict | None = None, memory_limit: int = 8, session_id: str = "default") -> dict:
        text = _safe_text(prompt)
        context_state = self.context_manager.update(
            session_id, text, explicit_goals=(context or {}).get("goals")
        )
        prior_context = " ".join(item["text"] for item in context_state["messages"][:-1][-8:])
        understanding = self.reader.understand(text, (context or {}).get("prior_text") or prior_context)
        recalled = self.memory.retrieve(text, limit=memory_limit)
        online_report = (
            self.online_learner.report()
            if self.online_learner is not None
            else {"learning_mode": "unavailable", "scored_episodes": 0, "drift_signals": []}
        )
        observation_agenda = (
            self.online_learner.propose_next_observations(limit=3)
            if self.online_learner is not None
            else []
        )
        learning_state = {
            "learning_mode": online_report.get("learning_mode", "unavailable"),
            "episodes_seen": online_report.get("episodes_seen", 0),
            "scored_episodes": online_report.get("scored_episodes", 0),
            "task_family_count": len(online_report.get("task_families", {})),
            "brier_score": online_report.get("brier_score"),
            "drift_signals": online_report.get("drift_signals", []),
            "context_buckets_retained": online_report.get("context_buckets_retained", 0),
            "retraining_required_for_observed_outcomes": False,
        }
        lower = text.casefold()
        reasoning: dict[str, Any] = {"status": "not_applicable", "method": "no_explicit_formal_task"}
        if lower.startswith(("方程式:", "方程式：", "solve:", "equation:")):
            expression = re.sub(r"^(方程式[:：]|solve:|equation:)\s*", "", text, flags=re.IGNORECASE)
            reasoning = self.proof_kernel.solve_linear_equation(expression)
        elif lower.startswith(("計算:", "計算：", "calculate:", "math:")):
            expression = re.sub(r"^(計算[:：]|calculate:|math:)\s*", "", text, flags=re.IGNORECASE)
            reasoning = self.reasoner.calculate(expression, (context or {}).get("variables"))
        elif lower.startswith(("論理:", "論理：", "logic:")):
            expression = re.sub(r"^(論理[:：]|logic:)\s*", "", text, flags=re.IGNORECASE)
            reasoning = self.reasoner.truth_table(expression)
        ideas = self.creativity.generate(text, understanding, recalled)
        emergence_markers = ("概念化", "理論化", "仮説を生成", "創発を実行", "discover concepts", "generate theories", "theorize")
        turn_count = context_state.get("turn_count", len(context_state.get("messages", [])))
        emergence_due = any(marker in lower for marker in emergence_markers) or (turn_count > 0 and turn_count % 5 == 0)
        concept_candidates = (
            self.concept_engine.discover()
            if emergence_due else {"status": "deferred_until_emergence_cycle", "concepts": []}
        )
        theory_candidates = (
            self.concept_engine.theorize()
            if emergence_due else {"status": "deferred_until_emergence_cycle", "theories": []}
        )
        meta = self.governance.estimate_confidence(
            evidence_refs=[
                ref for item in recalled.get("results", [])
                for ref in item.get("source_refs", [])
            ],
            sample_count=recalled.get("result_count", 0),
        )
        perspective_appraisal = self.self_model.appraise_other_perspective(text)
        previous_faculty_state = self.persistent_self.latest().get("state", {}).get("faculty_state", {})
        current_faculty_state = {
            "reasoning_status": reasoning.get("status"),
            "reading_status": understanding.get("status"),
            "retrieval_count": recalled.get("result_count", 0),
            "generated_idea_count": len(ideas.get("ideas", [])),
            "concept_candidate_count": len(concept_candidates.get("concepts", [])),
            "theory_candidate_count": len(theory_candidates.get("theories", [])),
            "experience_learning": {
                "learning_mode": learning_state["learning_mode"],
                "scored_episodes": learning_state["scored_episodes"],
                "brier_score": learning_state["brier_score"],
                "drift_signal_count": len(learning_state["drift_signals"]),
                "observation_agenda_count": len(observation_agenda),
            },
        }
        if isinstance(previous_faculty_state, dict) and "assessment" in previous_faculty_state:
            current_faculty_state["assessment"] = previous_faculty_state["assessment"]
        self_update = self.persistent_self.update({
            "current_focus": text[:240],
            "current_objective": context_state["active_goals"][-1] if context_state["active_goals"] else "understand_current_input",
            "active_plan": context_state["active_goals"][-8:],
            "attention_targets": [item["term"] for item in understanding.get("key_terms", [])[:12]],
            "uncertainty_state": {
                "reading_status": understanding.get("status"),
                "reasoning_status": reasoning.get("status"),
                "unresolved_references": understanding.get("unresolved_reference_cues", []),
                "memory_result_count": recalled.get("result_count", 0),
                "forecast_drift_signal_count": len(learning_state["drift_signals"]),
                "active_observation_agenda_count": len(observation_agenda),
            },
            "affect_appraisal": perspective_appraisal,
            "faculty_state": current_faculty_state,
            "last_observation": {
                "session_id": session_id,
                "intent": context_state["current_message"]["intent"],
                "message_id": context_state["current_message"]["message_id"],
            },
        })
        cycle_integration = self._integrate_cycle(
            understanding, reasoning, recalled, ideas, concept_candidates,
            theory_candidates, self_update,
            {
                **learning_state,
                "observation_agenda": observation_agenda,
            },
        )
        return {
            "status": "processed",
            "input": text,
            "cognitive_cycle": cycle_integration,
            "six_faculties": {
                "thought_reasoning": {
                    "result": reasoning,
                    "formal_scope": "bounded symbolic procedures; unsupported problems abstain",
                    "decomposition": understanding.get("sentences", [])[:12],
                },
                "understanding_reading": {
                    **understanding,
                    "persistent_context": context_state,
                    "intent_confidence": 0.35 if context_state["current_message"]["intent"] != "statement_or_unknown" else 0.15,
                    "intent_is_hypothesis": True,
                },
                "knowledge_memory": {
                    **recalled,
                    "hierarchy": self.memory_hierarchy.overview(),
                    "online_experience_model": learning_state,
                },
                "emergence_expression": {
                    **ideas,
                    "concept_candidates": concept_candidates,
                    "theory_candidates": theory_candidates,
                    "observation_agenda": observation_agenda,
                    "agenda_authority": "measurement_request_only_no_action_execution",
                },
                "governance_judgement": {
                    "metacognition": {
                        **meta,
                        "forecast_calibration": self.strategic_controller.calibration_report(),
                        "online_learning": learning_state,
                        "drift_signals": learning_state["drift_signals"],
                    },
                    "drift_signals": learning_state["drift_signals"],
                    "recommendations_are_advisory": True,
                    "automatic_fact_promotion": False,
                    "generated_hypotheses_require_validation": True,
                },
                "self_subjectivity": {
                    "self_model": self.self_model.snapshot(),
                    "persistent_perspective": self.persistent_self.introspect(),
                    "self_model_update": self_update,
                    "context_state": context_state,
                    "perspective_appraisal": perspective_appraisal,
                    "learning_state": learning_state,
                },
            },
            "epistemic_boundary": (
                "This output is produced by bounded, inspectable algorithms. Unsupported "
                "semantics, mathematical claims, emotions, and consciousness are not inferred as facts."
            ),
        }
