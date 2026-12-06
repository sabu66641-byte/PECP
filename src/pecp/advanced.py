"""Advanced, bounded capabilities for PECP's six integrated faculties.

All persistent updates are append-only, provenance-labelled, and explicitly
unverified until their corresponding validation path succeeds.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import itertools
import json
import math
import re
from typing import Any


MAX_PROOF_DEPTH = 128
MAX_PROOF_NODES = 10_000
MAX_SEARCH_STATES = 20_000
MAX_CONTEXT_MESSAGES = 30
MAX_ACTIVE_GOALS = 64
MAX_TERM_EXPONENT = 8
MAX_POLYNOMIAL_TERMS = 2_000


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value: Any) -> str:
    return hashlib.sha256(_dump(value).encode("utf-8")).hexdigest()


def _tokens(text: str) -> list[str]:
    text = str(text or "").casefold()
    words = re.findall(r"[a-z0-9_]{2,}", text)
    for run in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", text):
        words.extend([run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)])
    return words[:2_000]


def _valid_ref(value: str) -> bool:
    return isinstance(value, str) and value.startswith(("https://", "http://", "observation://", "memory://"))


def _latest_event(kernel: Any, event_type: str, *, key: str | None = None, value: str | None = None):
    for event in reversed(kernel.read_events()):
        if event.get("event_type") != event_type:
            continue
        payload = event.get("payload", {})
        if key is None or payload.get(key) == value:
            return payload
    return None


class PolynomialNormalizer:
    """Exact rational polynomial normalization for a deliberately small term language."""

    @classmethod
    def normalize(cls, expression: str) -> dict[tuple[tuple[str, int], ...], Fraction]:
        if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
            raise ValueError("invalid_term")
        tree = ast.parse(expression, mode="eval")
        if len(list(ast.walk(tree))) > 160:
            raise ValueError("term_complexity_limit")
        result = cls._visit(tree.body)
        if any(abs(value.numerator) > 10**18 or value.denominator > 10**12 for value in result.values()):
            raise ValueError("coefficient_limit")
        return {key: value for key, value in result.items() if value}

    @staticmethod
    def _add(left: dict, right: dict, sign: int = 1) -> dict:
        out = dict(left)
        for monomial, coefficient in right.items():
            out[monomial] = out.get(monomial, Fraction(0)) + sign * coefficient
        return {key: value for key, value in out.items() if value}

    @staticmethod
    def _multiply(left: dict, right: dict) -> dict:
        out: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for lm, lc in left.items():
            for rm, rc in right.items():
                powers = dict(lm)
                for name, exponent in rm:
                    powers[name] = powers.get(name, 0) + exponent
                key = tuple(sorted((name, power) for name, power in powers.items() if power))
                out[key] = out.get(key, Fraction(0)) + lc * rc
                if len(out) > MAX_POLYNOMIAL_TERMS:
                    raise ValueError("polynomial_term_limit")
        return out

    @classmethod
    def _visit(cls, node: ast.AST) -> dict:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return {(): Fraction(node.value)}
        if isinstance(node, ast.Name):
            return {((node.id, 1),): Fraction(1)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = cls._visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else {key: -coefficient for key, coefficient in value.items()}
        if isinstance(node, ast.BinOp):
            left = cls._visit(node.left)
            right = cls._visit(node.right)
            if isinstance(node.op, ast.Add):
                return cls._add(left, right)
            if isinstance(node.op, ast.Sub):
                return cls._add(left, right, -1)
            if isinstance(node.op, ast.Mult):
                return cls._multiply(left, right)
            if isinstance(node.op, ast.Pow):
                if len(right) != 1 or () not in right or right[()] < 0 or right[()].denominator != 1:
                    raise ValueError("power_must_be_nonnegative_integer_constant")
                exponent = int(right[()])
                if exponent > MAX_TERM_EXPONENT:
                    raise ValueError("power_limit")
                value = {(): Fraction(1)}
                for _ in range(exponent):
                    value = cls._multiply(value, left)
                return value
            if isinstance(node.op, ast.Div):
                if set(right) != {()} or right[()] == 0:
                    raise ValueError("division_must_be_by_nonzero_constant")
                return {key: value / right[()] for key, value in left.items()}
        raise ValueError("unsupported_polynomial_term")


class ProofKernel:
    """Small proof checker: every derived result is reconstructed from checked rules."""

    def __init__(self, propositional_engine: Any) -> None:
        self.propositional_engine = propositional_engine
        self._logic_engine = propositional_engine

    @staticmethod
    def formula(op: str, **fields) -> dict:
        return {"op": op, **fields}

    @staticmethod
    def substitute_term(expression: str, variable: str, replacement: str) -> str:
        tree = ast.parse(expression, mode="eval")
        import copy
        replacement_tree = ast.parse(replacement, mode="eval").body

        class Replace(ast.NodeTransformer):
            def visit_Name(self, node):
                return ast.copy_location(copy.deepcopy(replacement_tree), node) if node.id == variable else node

        updated = Replace().visit(tree)
        ast.fix_missing_locations(updated)
        return ast.unparse(updated.body)

    @classmethod
    def substitute_formula(cls, formula: dict, variable: str, replacement: str) -> dict:
        if not isinstance(formula, dict) or "op" not in formula:
            raise ValueError("malformed_formula")
        op = formula["op"]
        if op in {"eq", "lt", "le", "gt", "ge"}:
            return {"op": op,
                    "left": cls.substitute_term(formula["left"], variable, replacement),
                    "right": cls.substitute_term(formula["right"], variable, replacement)}
        if op == "atom":
            return {"op": "atom", "name": formula["name"],
                    "args": [cls.substitute_term(term, variable, replacement) for term in formula.get("args", [])]}
        if op in {"true", "false"}:
            return dict(formula)
        if op == "forall":
            if formula["var"] == variable:
                return dict(formula)
            return {"op": "forall", "var": formula["var"],
                    "domain": formula.get("domain", "any"),
                    "body": cls.substitute_formula(formula["body"], variable, replacement)}
        if op == "not":
            return {"op": "not", "arg": cls.substitute_formula(formula["arg"], variable, replacement)}
        if op in {"and", "or"}:
            return {"op": op, "args": [cls.substitute_formula(x, variable, replacement) for x in formula["args"]]}
        if op in {"implies", "iff"}:
            return {"op": op,
                    "left": cls.substitute_formula(formula["left"], variable, replacement),
                    "right": cls.substitute_formula(formula["right"], variable, replacement)}
        raise ValueError("unsupported_formula_operator:" + str(op))

    @classmethod
    def free_variables(cls, formula: dict) -> set[str]:
        op = formula["op"]
        if op in {"eq", "lt", "le", "gt", "ge"}:
            return cls.term_variables(formula["left"]) | cls.term_variables(formula["right"])
        if op == "atom":
            out = set()
            for term in formula.get("args", []):
                out |= cls.term_variables(term)
            return out
        if op in {"true", "false"}:
            return set()
        if op == "forall":
            return cls.free_variables(formula["body"]) - {formula["var"]}
        if op == "not":
            return cls.free_variables(formula["arg"])
        if op in {"and", "or"}:
            return set().union(*(cls.free_variables(x) for x in formula["args"]))
        if op in {"implies", "iff"}:
            return cls.free_variables(formula["left"]) | cls.free_variables(formula["right"])
        raise ValueError("unknown_formula_operator")

    @staticmethod
    def term_variables(expression: str) -> set[str]:
        tree = ast.parse(expression, mode="eval")
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
                   ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Constant, ast.Name)
        if any(not isinstance(node, allowed) for node in ast.walk(tree)):
            raise ValueError("unsupported_term_syntax")
        return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

    def validate_formula(self, formula: dict, depth: int = 0) -> None:
        if depth > 64 or not isinstance(formula, dict):
            raise ValueError("formula_depth_or_shape_invalid")
        op = formula.get("op")
        if op in {"eq", "lt", "le", "gt", "ge"}:
            PolynomialNormalizer.normalize(formula.get("left", ""))
            PolynomialNormalizer.normalize(formula.get("right", ""))
            return
        if op == "atom":
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", str(formula.get("name", ""))):
                raise ValueError("invalid_predicate_name")
            if not isinstance(formula.get("args", []), list):
                raise ValueError("predicate_args_must_be_list")
            for term in formula.get("args", []):
                PolynomialNormalizer.normalize(term)
            return
        if op in {"true", "false"}:
            return
        if op == "logic_tautology":
            table = self._logic_engine.truth_table(formula.get("expression", ""))
            if table.get("classification") != "tautology":
                raise ValueError("invalid_logic_tautology_formula")
            return
        if op == "not":
            self.validate_formula(formula.get("arg"), depth + 1)
            return
        if op in {"and", "or"}:
            args = formula.get("args")
            if not isinstance(args, list) or len(args) < 2:
                raise ValueError("connective_requires_at_least_two_arguments")
            for item in args:
                self.validate_formula(item, depth + 1)
            return
        if op in {"implies", "iff"}:
            self.validate_formula(formula.get("left"), depth + 1)
            self.validate_formula(formula.get("right"), depth + 1)
            return
        if op == "forall":
            variable = formula.get("var")
            if not isinstance(variable, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", variable):
                raise ValueError("invalid_bound_variable")
            if formula.get("domain", "any") not in {"any", "nat"}:
                raise ValueError("unsupported_quantifier_domain")
            self.validate_formula(formula.get("body"), depth + 1)
            return
        raise ValueError("unsupported_formula_operator:" + str(op))

    def check(self, proof: dict, assumptions: list[dict] | None = None) -> dict:
        context = list(assumptions or [])
        for assumption in context:
            self.validate_formula(assumption)
        trace: list[dict] = []
        conclusion = self._check(proof, context, trace, 0, [0])
        return {
            "valid": True,
            "conclusion": conclusion,
            "checked_steps": len(trace),
            "proof_trace": trace,
            "checker": "PECP_PROOF_KERNEL_V1",
        }

    def _check(self, proof: dict, assumptions: list[dict], trace: list[dict], depth: int, counter: list[int]) -> dict:
        if depth > MAX_PROOF_DEPTH:
            raise ValueError("proof_depth_limit")
        counter[0] += 1
        if counter[0] > MAX_PROOF_NODES:
            raise ValueError("proof_node_limit")
        if not isinstance(proof, dict):
            raise ValueError("proof_node_must_be_object")
        rule = proof.get("rule")
        result: dict
        if rule == "assumption":
            formula = proof.get("formula")
            self.validate_formula(formula)
            if formula not in assumptions:
                raise ValueError("assumption_not_in_context")
            result = formula
        elif rule == "true_intro":
            result = {"op": "true"}
        elif rule == "false_elim":
            premise = self._check(proof["proof"], assumptions, trace, depth + 1, counter)
            if premise.get("op") != "false":
                raise ValueError("false_elimination_requires_false")
            result = proof["conclusion"]
            self.validate_formula(result)
        elif rule == "contradiction":
            left = self._check(proof["left"], assumptions, trace, depth + 1, counter)
            right = self._check(proof["right"], assumptions, trace, depth + 1, counter)
            if right.get("op") != "not" or right.get("arg") != left:
                if left.get("op") != "not" or left.get("arg") != right:
                    raise ValueError("contradiction_requires_formula_and_its_negation")
            result = {"op": "false"}
        elif rule == "and_intro":
            left = self._check(proof["left"], assumptions, trace, depth + 1, counter)
            right = self._check(proof["right"], assumptions, trace, depth + 1, counter)
            result = {"op": "and", "args": [left, right]}
        elif rule in {"and_elim_left", "and_elim_right"}:
            premise = self._check(proof["proof"], assumptions, trace, depth + 1, counter)
            if premise.get("op") != "and" or len(premise.get("args", [])) != 2:
                raise ValueError("conjunction_elimination_requires_binary_and")
            result = premise["args"][0 if rule.endswith("left") else 1]
        elif rule == "implies_intro":
            assumption = proof["assumption"]
            self.validate_formula(assumption)
            conclusion = self._check(proof["proof"], assumptions + [assumption], trace, depth + 1, counter)
            result = {"op": "implies", "left": assumption, "right": conclusion}
        elif rule == "implies_elim":
            implication = self._check(proof["implication"], assumptions, trace, depth + 1, counter)
            argument = self._check(proof["argument"], assumptions, trace, depth + 1, counter)
            if implication.get("op") != "implies" or implication["left"] != argument:
                raise ValueError("modus_ponens_mismatch")
            result = implication["right"]
        elif rule in {"or_intro_left", "or_intro_right"}:
            premise = self._check(proof["proof"], assumptions, trace, depth + 1, counter)
            other = proof["other"]
            self.validate_formula(other)
            result = {"op": "or", "args": [premise, other] if rule.endswith("left") else [other, premise]}
        elif rule == "or_elim":
            disjunction = self._check(proof["disjunction"], assumptions, trace, depth + 1, counter)
            if disjunction.get("op") != "or" or len(disjunction.get("args", [])) != 2:
                raise ValueError("disjunction_elimination_requires_binary_or")
            left = self._check(proof["left_case"], assumptions + [disjunction["args"][0]], trace, depth + 1, counter)
            right = self._check(proof["right_case"], assumptions + [disjunction["args"][1]], trace, depth + 1, counter)
            if left != right:
                raise ValueError("disjunction_cases_have_different_conclusions")
            result = left
        elif rule == "not_intro":
            assumption = proof["assumption"]
            self.validate_formula(assumption)
            conclusion = self._check(proof["proof"], assumptions + [assumption], trace, depth + 1, counter)
            if conclusion.get("op") != "false":
                raise ValueError("negation_introduction_requires_contradiction")
            result = {"op": "not", "arg": assumption}
        elif rule == "eq_refl":
            term = proof["term"]
            PolynomialNormalizer.normalize(term)
            result = {"op": "eq", "left": term, "right": term}
        elif rule == "eq_sym":
            premise = self._check(proof["proof"], assumptions, trace, depth + 1, counter)
            if premise.get("op") != "eq":
                raise ValueError("equality_symmetry_requires_equality")
            result = {"op": "eq", "left": premise["right"], "right": premise["left"]}
        elif rule == "eq_trans":
            first = self._check(proof["first"], assumptions, trace, depth + 1, counter)
            second = self._check(proof["second"], assumptions, trace, depth + 1, counter)
            if first.get("op") != "eq" or second.get("op") != "eq" or PolynomialNormalizer.normalize(first["right"]) != PolynomialNormalizer.normalize(second["left"]):
                raise ValueError("equality_transitivity_mismatch")
            result = {"op": "eq", "left": first["left"], "right": second["right"]}
        elif rule == "arith_eq":
            formula = proof["formula"]
            self.validate_formula(formula)
            if formula.get("op") != "eq":
                raise ValueError("arith_eq_requires_equality_formula")
            if PolynomialNormalizer.normalize(formula["left"]) != PolynomialNormalizer.normalize(formula["right"]):
                raise ValueError("polynomial_identity_not_valid")
            result = formula
        elif rule == "forall_intro":
            variable = proof["variable"]
            if not isinstance(variable, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", variable):
                raise ValueError("invalid_bound_variable")
            if proof.get("domain", "any") not in {"any", "nat"}:
                raise ValueError("unsupported_quantifier_domain")
            if any(variable in self.free_variables(item) for item in assumptions):
                raise ValueError("forall_eigenvariable_occurs_free_in_assumptions")
            body = self._check(proof["proof"], assumptions, trace, depth + 1, counter)
            result = {"op": "forall", "var": variable, "domain": proof.get("domain", "any"), "body": body}
        elif rule == "forall_elim":
            quantified = self._check(proof["proof"], assumptions, trace, depth + 1, counter)
            if quantified.get("op") != "forall":
                raise ValueError("forall_elimination_requires_universal_formula")
            result = self.substitute_formula(quantified["body"], quantified["var"], proof["term"])
        elif rule == "induction":
            quantified = proof["formula"]
            self.validate_formula(quantified)
            if quantified.get("op") != "forall" or quantified.get("domain") != "nat":
                raise ValueError("induction_conclusion_must_be_forall_nat")
            variable = quantified["var"]
            body = quantified["body"]
            base_formula = self.substitute_formula(body, variable, "0")
            successor_formula = self.substitute_formula(body, variable, f"({variable} + 1)")
            base_result = self._check(proof["base"], assumptions, trace, depth + 1, counter)
            if base_result != base_formula:
                raise ValueError("induction_base_does_not_match")
            step_expected = {"op": "implies", "left": body, "right": successor_formula}
            step_result = self._check(proof["step"], assumptions, trace, depth + 1, counter)
            if step_result != step_expected:
                raise ValueError("induction_step_does_not_match")
            result = quantified
        elif rule == "truth_table":
            expression = proof["expression"]
            table = self.propositional_engine.truth_table(expression)
            if table.get("status") != "evaluated" or table.get("classification") != "tautology":
                raise ValueError("truth_table_does_not_prove_tautology")
            result = {"op": "logic_tautology", "expression": expression}
        else:
            raise ValueError("unknown_proof_rule:" + str(rule))
        trace.append({"step": counter[0], "rule": rule, "conclusion": result})
        return result

    def solve_linear_equation(self, equation: str) -> dict:
        """Solve a single-variable linear polynomial equation with exact rational arithmetic."""
        if not isinstance(equation, str) or len(equation) > 512:
            return {"status": "unsupported_or_invalid", "reason": "equation_input_limit"}
        parts = re.split(r"(?<![<>=!])=(?!=)", equation)
        if len(parts) != 2 or not all(part.strip() for part in parts):
            return {"status": "unsupported_or_invalid", "reason": "equation_must_contain_one_equals_sign"}
        try:
            left = PolynomialNormalizer.normalize(parts[0].strip())
            right = PolynomialNormalizer.normalize(parts[1].strip())
            difference = PolynomialNormalizer._add(left, right, -1)
            variables = sorted({
                name for polynomial in (left, right)
                for monomial in polynomial for name, _ in monomial
            })
            if len(variables) != 1:
                return {"status": "unsupported_or_invalid", "reason": "exactly_one_variable_required"}
            variable = variables[0]
            if any(sum(power for _, power in monomial) > 1 or
                   any(name != variable for name, _ in monomial) for monomial in difference):
                return {"status": "unsupported_or_invalid", "reason": "equation_must_be_linear"}
            coefficient = difference.get(((variable, 1),), Fraction(0))
            constant = difference.get((), Fraction(0))
            if coefficient == 0:
                return {
                    "status": "identity" if constant == 0 else "no_solution",
                    "variable": variable,
                    "method": "exact_rational_polynomial_analysis",
                }
            solution = -constant / coefficient
            residual = coefficient * solution + constant
            if residual != 0:
                raise ArithmeticError("solution_certificate_failed")
            value = solution.numerator if solution.denominator == 1 else f"{solution.numerator}/{solution.denominator}"
            return {
                "status": "solved",
                "equation": equation,
                "solution": {variable: value},
                "exact": True,
                "certificate": {
                    "coefficient": f"{coefficient.numerator}/{coefficient.denominator}",
                    "constant": f"{constant.numerator}/{constant.denominator}",
                    "substitution_residual": "0",
                },
                "method": "exact_rational_linear_equation",
                "scope": "single-variable linear polynomial equations only",
            }
        except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            return {"status": "unsupported_or_invalid", "reason": str(exc)}

    def prove_tautology(self, expression: str) -> dict:
        table = self.propositional_engine.truth_table(expression)
        if table.get("status") != "evaluated" or table.get("classification") != "tautology":
            return {"status": "not_proved", "analysis": table, "proof": None}
        proof = {"rule": "truth_table", "expression": expression}
        verified = self.check(proof)
        return {"status": "proved", "statement": verified["conclusion"], "proof": proof, "verification": verified}

    def prove_identity(self, left: str, right: str) -> dict:
        formula = {"op": "eq", "left": left, "right": right}
        proof = {"rule": "arith_eq", "formula": formula}
        try:
            checked = self.check(proof)
            return {"status": "proved", "statement": formula, "proof": proof, "verification": checked}
        except (ValueError, SyntaxError, TypeError) as exc:
            return {"status": "not_proved", "statement": formula, "reason": str(exc), "proof": None}

    def prove_induction(self, formula: dict, base_proof: dict, step_proof: dict) -> dict:
        proof = {"rule": "induction", "formula": formula, "base": base_proof, "step": step_proof}
        try:
            checked = self.check(proof)
            return {"status": "proved", "statement": checked["conclusion"], "proof": proof, "verification": checked}
        except (ValueError, SyntaxError, TypeError, KeyError) as exc:
            return {"status": "not_proved", "statement": formula, "reason": str(exc), "proof": None}


    def prove_goal(
        self,
        goal: dict,
        assumptions: list[dict] | None = None,
        *,
        max_depth: int = 18,
        max_nodes: int = 512,
    ) -> dict:
        """Synthesize a bounded proof and independently check the resulting proof tree."""
        if (
            isinstance(max_depth, bool) or not isinstance(max_depth, int)
            or not 1 <= max_depth <= 64
            or isinstance(max_nodes, bool) or not isinstance(max_nodes, int)
            or not 1 <= max_nodes <= 4096
        ):
            raise ValueError("proof_search_budget_out_of_range")
        context = list(assumptions or [])
        try:
            self.validate_formula(goal)
            for item in context:
                self.validate_formula(item)
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            return {"status": "unsupported_or_invalid", "reason": str(exc), "proof": None}

        class SearchLimit(Exception):
            pass

        expanded = 0
        active: set[str] = set()
        memo: dict[str, dict | None] = {}

        def state_key(target: dict, environment: list[dict]) -> str:
            return json.dumps(
                {"goal": target, "assumptions": environment},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

        def search(target: dict, environment: list[dict], depth: int) -> dict | None:
            nonlocal expanded
            expanded += 1
            if expanded > max_nodes or depth > max_depth:
                raise SearchLimit()
            key = state_key(target, environment)
            if key in memo:
                return memo[key]
            if key in active:
                return None
            active.add(key)
            result: dict | None = None
            try:
                if target in environment:
                    result = {"rule": "assumption", "formula": target}
                else:
                    op = target.get("op")
                    if op == "true":
                        result = {"rule": "true_intro"}
                    elif op == "logic_tautology":
                        table = self.propositional_engine.truth_table(target.get("expression", ""))
                        if table.get("status") == "evaluated" and table.get("classification") == "tautology":
                            result = {"rule": "truth_table", "expression": target["expression"]}
                    elif op == "eq":
                        if PolynomialNormalizer.normalize(target["left"]) == PolynomialNormalizer.normalize(target["right"]):
                            result = {"rule": "arith_eq", "formula": target}
                    elif op == "and" and len(target.get("args", [])) == 2:
                        left = search(target["args"][0], environment, depth + 1)
                        if left is not None:
                            right = search(target["args"][1], environment, depth + 1)
                            if right is not None:
                                result = {"rule": "and_intro", "left": left, "right": right}
                    elif op == "implies":
                        antecedent = target["left"]
                        consequent = target["right"]
                        body = search(consequent, environment + [antecedent], depth + 1)
                        if body is not None:
                            result = {
                                "rule": "implies_intro",
                                "assumption": antecedent,
                                "proof": body,
                            }
                    elif op == "or" and len(target.get("args", [])) == 2:
                        left_goal, right_goal = target["args"]
                        left = search(left_goal, environment, depth + 1)
                        if left is not None:
                            result = {"rule": "or_intro_left", "proof": left, "other": right_goal}
                        else:
                            right = search(right_goal, environment, depth + 1)
                            if right is not None:
                                result = {"rule": "or_intro_right", "proof": right, "other": left_goal}
                    elif op == "not":
                        contradiction = search(
                            {"op": "false"},
                            environment + [target["arg"]],
                            depth + 1,
                        )
                        if contradiction is not None:
                            result = {
                                "rule": "not_intro",
                                "assumption": target["arg"],
                                "proof": contradiction,
                            }

                    if result is None and target.get("op") == "false":
                        for item in environment:
                            if item.get("op") == "not" and item.get("arg") in environment:
                                result = {
                                    "rule": "contradiction",
                                    "left": {"rule": "assumption", "formula": item["arg"]},
                                    "right": {"rule": "assumption", "formula": item},
                                }
                                break
                            negated = {"op": "not", "arg": item}
                            if negated in environment:
                                result = {
                                    "rule": "contradiction",
                                    "left": {"rule": "assumption", "formula": item},
                                    "right": {"rule": "assumption", "formula": negated},
                                }
                                break

                    if result is None:
                        for item in environment:
                            item_op = item.get("op")
                            if item_op == "false":
                                result = {
                                    "rule": "false_elim",
                                    "proof": {"rule": "assumption", "formula": item},
                                    "conclusion": target,
                                }
                                break
                            if item_op == "and" and len(item.get("args", [])) == 2:
                                if target == item["args"][0]:
                                    result = {
                                        "rule": "and_elim_left",
                                        "proof": {"rule": "assumption", "formula": item},
                                    }
                                    break
                                if target == item["args"][1]:
                                    result = {
                                        "rule": "and_elim_right",
                                        "proof": {"rule": "assumption", "formula": item},
                                    }
                                    break
                            if item_op == "implies" and item.get("right") == target:
                                antecedent_proof = search(item["left"], environment, depth + 1)
                                if antecedent_proof is not None:
                                    result = {
                                        "rule": "implies_elim",
                                        "implication": {"rule": "assumption", "formula": item},
                                        "argument": antecedent_proof,
                                    }
                                    break
                            if item_op == "or" and len(item.get("args", [])) == 2:
                                left_assumption, right_assumption = item["args"]
                                left_case = search(target, environment + [left_assumption], depth + 1)
                                if left_case is None:
                                    continue
                                right_case = search(target, environment + [right_assumption], depth + 1)
                                if right_case is not None:
                                    result = {
                                        "rule": "or_elim",
                                        "disjunction": {"rule": "assumption", "formula": item},
                                        "left_case": left_case,
                                        "right_case": right_case,
                                    }
                                    break
                memo[key] = result
                return result
            finally:
                active.discard(key)

        try:
            proof = search(goal, context, 0)
            if proof is None:
                return {
                    "status": "not_proved",
                    "reason": "no_derivation_found_within_supported_fragment",
                    "proof": None,
                    "search": {"expanded_nodes": expanded, "max_nodes": max_nodes, "max_depth": max_depth},
                }
            verification = self.check(proof, context)
            if verification.get("conclusion") != goal:
                return {
                    "status": "rejected",
                    "reason": "synthesized_proof_conclusion_mismatch",
                    "proof": None,
                    "search": {"expanded_nodes": expanded},
                }
            return {
                "status": "proved",
                "statement": goal,
                "proof": proof,
                "verification": verification,
                "search": {"expanded_nodes": expanded, "max_nodes": max_nodes, "max_depth": max_depth},
                "method": "bounded_backward_chaining_with_independent_kernel_check",
                "scope": "restricted intuitionistic propositional and polynomial-equality fragment",
            }
        except SearchLimit:
            return {
                "status": "bounded_out",
                "reason": "proof_search_budget_exhausted",
                "proof": None,
                "search": {"expanded_nodes": expanded, "max_nodes": max_nodes, "max_depth": max_depth},
            }
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            return {
                "status": "rejected",
                "reason": str(exc),
                "proof": None,
                "search": {"expanded_nodes": expanded},
            }


class FiniteConstraintSolver:
    """Bounded exhaustive constraint solver with a non-evaluating expression interpreter."""

    @staticmethod
    def _eval(node: ast.AST, values: dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool, type(None))):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError("unknown_constraint_variable:" + node.id)
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not bool(FiniteConstraintSolver._eval(node.operand, values))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = FiniteConstraintSolver._eval(node.operand, values)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
            left = FiniteConstraintSolver._eval(node.left, values)
            right = FiniteConstraintSolver._eval(node.right, values)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.FloorDiv): return left // right
            return left % right
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            values_list = [bool(FiniteConstraintSolver._eval(item, values)) for item in node.values]
            return all(values_list) if isinstance(node.op, ast.And) else any(values_list)
        if isinstance(node, ast.Compare):
            left = FiniteConstraintSolver._eval(node.left, values)
            for operator, comparator in zip(node.ops, node.comparators):
                right = FiniteConstraintSolver._eval(comparator, values)
                valid = (
                    (isinstance(operator, ast.Eq) and left == right) or
                    (isinstance(operator, ast.NotEq) and left != right) or
                    (isinstance(operator, ast.Lt) and left < right) or
                    (isinstance(operator, ast.LtE) and left <= right) or
                    (isinstance(operator, ast.Gt) and left > right) or
                    (isinstance(operator, ast.GtE) and left >= right)
                )
                if not valid:
                    return False
                left = right
            return True
        raise ValueError("unsupported_constraint_expression")

    def solve(self, domains: dict[str, list[Any]], constraints: list[str], *, max_states: int = MAX_SEARCH_STATES) -> dict:
        if not isinstance(domains, dict) or not domains:
            return {"status": "invalid", "reason": "domains_must_be_nonempty_object"}
        if not 1 <= max_states <= MAX_SEARCH_STATES:
            raise ValueError("max_states_out_of_range")
        names = sorted(domains)
        clean_domains = []
        for name in names:
            values = domains[name]
            if not isinstance(values, list) or not values or len(values) > 256:
                return {"status": "invalid", "reason": "invalid_domain:" + str(name)}
            clean_domains.append(values)
        expressions = []
        allowed = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
                   ast.UAdd, ast.USub, ast.BinOp, ast.Add, ast.Sub, ast.Mult,
                   ast.FloorDiv, ast.Mod, ast.Compare, ast.Eq, ast.NotEq, ast.Lt,
                   ast.LtE, ast.Gt, ast.GtE, ast.Name, ast.Load, ast.Constant)
        try:
            for expression in constraints:
                if not isinstance(expression, str) or len(expression) > 512:
                    raise ValueError("invalid_constraint")
                tree = ast.parse(expression, mode="eval")
                if len(list(ast.walk(tree))) > 100 or any(not isinstance(node, allowed) for node in ast.walk(tree)):
                    raise ValueError("unsupported_or_complex_constraint")
                expressions.append(tree.body)
            total = math.prod(len(values) for values in clean_domains)
            if total > max_states:
                return {"status": "bounded_out", "states_required": total, "max_states": max_states}
            solutions = []
            tested = 0
            for combination in itertools.product(*clean_domains):
                assignment = dict(zip(names, combination))
                tested += 1
                if all(bool(self._eval(expression, assignment)) for expression in expressions):
                    solutions.append(assignment)
            return {
                "status": "solved" if solutions else "unsatisfiable",
                "solutions": solutions[:100],
                "solution_count": len(solutions),
                "states_tested": tested,
                "exhaustive": True,
                "constraints": constraints,
            }
        except (SyntaxError, TypeError, ValueError, ZeroDivisionError) as exc:
            return {"status": "invalid", "reason": str(exc)}


class LongContextManager:
    """Persistent session context with explicit intent, referents, goals and history."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    @staticmethod
    def classify_intent(text: str) -> str:
        source = text.casefold()
        if re.search(r"(なぜ|どうして|何故|ですか|でしょうか|\?|？|why|how|what)", source):
            return "question"
        if re.search(r"(して|してください|お願い|実装|作成|調べ|直して|計画|please|implement|create)", source):
            return "request"
        if re.search(r"(違う|ではなく|訂正|つまり|正確には|not that|correction)", source):
            return "correction"
        if re.search(r"(賛成|そうです|その通り|同意|agree)", source):
            return "agreement"
        return "statement_or_unknown"

    @staticmethod
    def extract_goals(text: str) -> list[str]:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?。！？])\s*|[\r\n]+", text) if part.strip()]
        markers = ("目標", "目的", "したい", "必要", "実装", "完成", "改善", "must", "goal", "need", "want")
        return [sentence[:240] for sentence in sentences if any(marker in sentence.casefold() for marker in markers)][:8]

    @staticmethod
    def semantic_relations(text: str) -> dict:
        source = str(text or "")[:20_000]
        relations = []
        patterns = [
            (r"([^。！？.!?、,]{1,40}?)は([^。！？.!?、,]{1,60}?)(?:です|である|となる|になる)", "subject_predicate"),
            (r"([^。！？.!?、,]{1,40}?)が([^。！？.!?、,]{1,40}?)を([^。！？.!?、,]{1,40}?)(?:する|した|します|したい)", "agent_action_object"),
            (r"([^。！？.!?、,]{1,40}?)ため([^。！？.!?、,]{1,60})", "cause_effect_candidate"),
            (r"([^。！？.!?、,]{1,40}?)ので([^。！？.!?、,]{1,60})", "cause_effect_candidate"),
            (r"([A-Za-z][A-Za-z0-9_ ]{0,40}?)\s+(causes|improves|reduces|requires|enables|depends on)\s+([A-Za-z][A-Za-z0-9_ ]{0,60})", "predicate_relation"),
            (r"if\s+(.{1,60}?),\s*(.{1,80})", "conditional_relation"),
        ]
        for pattern, relation_type in patterns:
            for match in re.finditer(pattern, source, flags=re.IGNORECASE):
                relations.append({
                    "type": relation_type,
                    "slots": [part.strip() for part in match.groups()],
                    "confidence": 0.45,
                    "status": "syntactic_hypothesis",
                })
                if len(relations) >= 20:
                    break
            if len(relations) >= 20:
                break
        negation_markers = ("ない", "ません", "ではない", "not", "never", "no longer")
        modality_markers = ("かもしれない", "可能性", "おそらく", "推定", "may", "might", "could", "possibly")
        causal_markers = ("なぜなら", "ため", "ので", "because", "therefore", "causes")
        conditional_markers = ("もし", "なら", "場合", "if", "unless")
        return {
            "relations": relations,
            "negation_present": any(marker in source.casefold() for marker in negation_markers),
            "uncertainty_or_modality_present": any(marker in source.casefold() for marker in modality_markers),
            "causal_discourse_present": any(marker in source.casefold() for marker in causal_markers),
            "conditional_discourse_present": any(marker in source.casefold() for marker in conditional_markers),
            "boundary": "Patterns are candidate semantic frames and require contextual validation.",
        }

    @staticmethod
    def _rank_referents(
        messages: list[dict],
        active_goals: list[str] | None = None,
        *,
        limit: int = 8,
    ) -> list[dict]:
        """Rank candidate antecedents using transparent salience features."""
        recent = messages[-8:]
        if not recent:
            return []
        counts: Counter = Counter()
        last_seen: dict[str, int] = {}
        origins: dict[str, str] = {}
        goal_terms = set(_tokens(" ".join(str(item) for item in (active_goals or []))))
        stop = {"this", "that", "they", "them", "with", "from", "into", "then", "there"}
        for index, message in enumerate(recent):
            terms = message.get("tokens") or _tokens(message.get("text", ""))
            for term in set(str(value) for value in terms):
                if len(term) < 2 or term.casefold() in stop:
                    continue
                counts[term] += 1
                last_seen[term] = index
                origins[term] = str(message.get("message_id", ""))
        if not counts:
            return []
        peak = max(counts.values())
        ranked = []
        total = len(recent)
        for term, count in counts.items():
            recency = (last_seen[term] + 1) / total
            frequency = count / peak
            goal_alignment = 1.0 if term in goal_terms else 0.0
            score = 0.60 * recency + 0.25 * frequency + 0.15 * goal_alignment
            ranked.append({
                "term": term,
                "ranking_strength": round(score, 4),
                "recency": round(recency, 4),
                "frequency": count,
                "goal_aligned": bool(goal_alignment),
                "source_message_id": origins[term],
            })
        ranked.sort(key=lambda item: (-item["ranking_strength"], -item["frequency"], item["term"]))
        return ranked[:limit]

    def state(self, session_id: str) -> dict:
        events = [
            event["payload"] for event in self.kernel.read_events()
            if event.get("event_type") == "cognitive_context_updated"
            and event.get("payload", {}).get("session_id") == session_id
        ]
        archived = {
            item["payload"].get("message_id")
            for item in self.kernel.read_events()
            if item.get("event_type") == "cognitive_context_pruned"
            and item.get("payload", {}).get("session_id") == session_id
        }
        messages = []
        for item in events:
            candidates = item.get("messages", [])
            if item.get("message"):
                candidates = [item["message"]]
            for message in candidates:
                if message.get("message_id") not in archived:
                    messages.append(message)
        messages = messages[-MAX_CONTEXT_MESSAGES:]
        latest = events[-1] if events else {}
        return {
            "session_id": session_id,
            "turn_count": len(events),
            "messages": messages,
            "active_goals": latest.get("active_goals", [])[-MAX_ACTIVE_GOALS:],
            "referents": latest.get("referents", [])[-32:],
            "unresolved_questions": latest.get("unresolved_questions", [])[-16:],
            "rolling_summary": latest.get("rolling_summary", ""),
        }

    def update(self, session_id: str, text: str, *, explicit_goals: list[str] | None = None) -> dict:
        session = str(session_id).strip()[:120]
        source = str(text or "").strip()[:20_000]
        if not session or not source:
            raise ValueError("session_id_and_text_required")
        previous = self.state(session)
        tokens = list(dict.fromkeys(_tokens(source)))
        message = {
            "message_id": _hash({"session": session, "turn": previous["turn_count"] + 1, "text": source})[:24],
            "text": source,
            "intent": self.classify_intent(source),
            "tokens": tokens[:64],
            "goals": self.extract_goals(source),
        }
        messages = (previous["messages"] + [message])[-MAX_CONTEXT_MESSAGES:]
        if explicit_goals is not None and not isinstance(explicit_goals, list):
            raise ValueError("explicit_goals_must_be_list")
        goals = list(dict.fromkeys(previous["active_goals"] + message["goals"] + list(explicit_goals or [])))[-MAX_ACTIVE_GOALS:]
        unresolved = list(previous["unresolved_questions"])
        if message["intent"] == "question":
            unresolved.append(source[:240])
        elif message["intent"] in {"correction", "agreement"}:
            unresolved = unresolved[-16:]
        referents = list(dict.fromkeys(previous["referents"][-24:] + tokens[-16:]))[-32:]
        counts = Counter(token for item in messages for token in item["tokens"])
        salient = [token for token, _ in counts.most_common(12)]
        summary = " / ".join(salient)
        payload = {
            "session_id": session,
            "turn_count": previous["turn_count"] + 1,
            "message": message,
            "active_goals": goals,
            "referents": referents,
            "unresolved_questions": unresolved[-16:],
            "rolling_summary": summary,
            "last_intent": message["intent"],
        }
        self.kernel._append("cognitive_context_updated", payload, "PECP")
        pronouns = [word for word in ("それ", "これ", "あれ", "それら", "これら", "it", "this", "that", "they") if word in source.casefold()]
        antecedent_details = self._rank_referents(
            previous["messages"], previous["active_goals"], limit=8
        ) if pronouns else []
        antecedents = [item["term"] for item in antecedent_details]
        top = antecedent_details[0] if antecedent_details else None
        margin = (
            top["ranking_strength"] - antecedent_details[1]["ranking_strength"]
            if top and len(antecedent_details) > 1
            else (top["ranking_strength"] if top else 0.0)
        )
        selected = (
            top["term"] if top and top["ranking_strength"] >= 0.82 and margin >= 0.18
            else None
        )
        return {
            **payload,
            "messages": messages,
            "current_message": message,
            "coreference_hypothesis": {
                "pronouns_detected": pronouns,
                "candidate_antecedents": antecedents,
                "candidate_details": antecedent_details,
                "selected_candidate": selected,
                "resolved": selected is not None,
                "requires_confirmation": bool(pronouns) and selected is None,
                "ranking_method": "recency_frequency_goal_alignment",
                "confidence": None,
                "ranking_strength": top["ranking_strength"] if top else 0.0,
                "interpretation": "ranked_hypotheses_not_semantic_proof",
            },
            "semantic_frame": {
                "entities": tokens[:32],
                "intent": message["intent"],
                "goal_candidates": message["goals"],
                "relations": self.semantic_relations(source),
                "temporal_context": {"turn_index": payload["turn_count"], "session_id": session},
            },
        }

    def prune(self, session_id: str, *, keep_recent: int = 20) -> dict:
        if not 1 <= keep_recent <= MAX_CONTEXT_MESSAGES:
            raise ValueError("keep_recent_out_of_range")
        state = self.state(session_id)
        to_archive = state["messages"][:-keep_recent]
        for message in to_archive:
            self.kernel._append("cognitive_context_pruned", {
                "session_id": session_id,
                "message_id": message["message_id"],
                "reason": "bounded_context_retention",
            }, "PECP")
        return {"archived_message_count": len(to_archive), "kept_message_count": min(len(state["messages"]), keep_recent), "source_history_preserved_in_journal": True}


class HierarchicalMemory:
    """Semantic/episodic/procedural memory hierarchy with reversible archive control."""

    def __init__(self, kernel: Any, skill_learner: Any) -> None:
        self.kernel = kernel
        self.skill_learner = skill_learner

    def archived_episode_ids(self) -> set[str]:
        return {
            event.get("payload", {}).get("episode_id")
            for event in self.kernel.read_events()
            if event.get("event_type") == "memory_episode_archived"
        }

    def overview(self) -> dict:
        semantic = self.kernel.retrieve(limit=100)
        episodes = self.kernel.episodes(limit=10_000)
        archived = self.archived_episode_ids()
        active = [item for item in episodes if item["episode_id"] not in archived]
        by_family: dict[str, list[dict]] = defaultdict(list)
        for item in active:
            by_family[item["task_family"]].append(item)
        procedures = self.skill_learner.latest_skills()
        return {
            "levels": {
                "semantic": {
                    "trusted_record_count": len(semantic),
                    "categories": sorted({label for item in semantic for label in item.get("labels", [])}),
                },
                "episodic": {
                    "active_count": len(active),
                    "archived_count": len(archived),
                    "task_families": {key: len(value) for key, value in by_family.items()},
                },
                "procedural": {
                    "validated_skill_count": len(procedures),
                    "task_families": sorted(procedures),
                },
                "conceptual": {
                    "candidate_concept_count": sum(1 for event in self.kernel.read_events() if event.get("event_type") == "concept_candidate_created"),
                    "candidate_theory_count": sum(1 for event in self.kernel.read_events() if event.get("event_type") == "theory_candidate_created"),
                },
            },
            "storage_policy": "append_only_audit_with_reversible_logical_archival",
        }

    def consolidate(self, *, minimum_support: int = 3) -> dict:
        if not 2 <= minimum_support <= 100:
            raise ValueError("minimum_support_out_of_range")
        archived = self.archived_episode_ids()
        episodes = [item for item in self.kernel.episodes(limit=10_000) if item["episode_id"] not in archived]
        grouped: dict[str, list[dict]] = defaultdict(list)
        for item in episodes:
            grouped[item["task_family"]].append(item)
        proposals = []
        for family, items in grouped.items():
            if len(items) < minimum_support:
                continue
            actions = Counter(item["action"] for item in items)
            dominant_action, count = actions.most_common(1)[0]
            rate = count / len(items)
            if rate < 0.6:
                continue
            support_ids = [item["episode_id"] for item in items]
            proposal_id = _hash({"family": family, "support": support_ids, "action": dominant_action})[:24]
            if any(event.get("event_type") == "memory_consolidation_proposed"
                   and event.get("payload", {}).get("proposal_id") == proposal_id
                   for event in self.kernel.read_events()):
                continue
            proposal = {
                "proposal_id": proposal_id,
                "task_family": family,
                "candidate_pattern": {"action": dominant_action, "observed_frequency": count, "sample_count": len(items)},
                "support_episode_ids": support_ids,
                "empirical_frequency": round(rate, 4),
                "status": "unverified_consolidation_candidate",
                "validation_plan": "Validate on chronologically later episodes from this task family.",
                "not_a_trusted_fact": True,
            }
            self.kernel._append("memory_consolidation_proposed", proposal, "PECP")
            proposals.append(proposal)
        return {"status": "proposals_created" if proposals else "no_supported_pattern", "proposals": proposals}

    def control_forgetting(self, *, max_active_episodes: int = 2_000) -> dict:
        if not 1 <= max_active_episodes <= 10_000:
            raise ValueError("max_active_episodes_out_of_range")
        archived = self.archived_episode_ids()
        active = [item for item in self.kernel.episodes(limit=10_000) if item["episode_id"] not in archived]
        excess = max(0, len(active) - max_active_episodes)
        candidates = sorted(
            (item for item in active if item.get("success") is not True),
            key=lambda item: (
                item.get("success") is False,
                item.get("recorded_at", ""),
                item.get("event_seq", 0),
            ),
        )[:excess]
        for item in candidates:
            self.kernel._append("memory_episode_archived", {
                "episode_id": item["episode_id"],
                "reason": "bounded_retention_low_priority",
                "original_event_seq": item["event_seq"],
                "reversible": True,
            }, "PECP")
        return {
            "archived_count": len(candidates),
            "active_before": len(active),
            "active_after": len(active) - len(candidates),
            "successful_episodes_deleted": 0,
            "audit_history_deleted": False,
        }


class ConceptTheoryEngine:
    """Discover compositional concepts and falsifiable theory candidates from episodes."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    def discover(self, observations: list[str] | None = None, *, minimum_support: int = 2) -> dict:
        if not 2 <= minimum_support <= 100:
            raise ValueError("minimum_support_out_of_range")
        if observations is not None and (not isinstance(observations, list) or any(not isinstance(row, str) for row in observations)):
            raise ValueError("observations_must_be_a_list_of_strings")
        rows = list(observations or [])
        if not rows:
            rows = [
                json.dumps({"context": item.get("context"), "action": item.get("action"), "outcome": item.get("outcome")}, ensure_ascii=False)
                for item in self.kernel.episodes(limit=1_000)
            ]
        feature_sets = [set(_tokens(row)) for row in rows if str(row).strip()]
        pair_support: Counter = Counter()
        examples: dict[tuple[str, str], list[int]] = defaultdict(list)
        for index, terms in enumerate(feature_sets):
            for left, right in itertools.combinations(sorted(terms)[:32], 2):
                pair_support[(left, right)] += 1
                if len(examples[(left, right)]) < 20:
                    examples[(left, right)].append(index)
        existing = {
            event.get("payload", {}).get("concept_id")
            for event in self.kernel.read_events()
            if event.get("event_type") == "concept_candidate_created"
        }
        concepts = []
        for (left, right), support in pair_support.most_common(50):
            if support < minimum_support:
                continue
            concept_id = _hash({"components": [left, right], "support": support, "examples": examples[(left, right)]})[:24]
            concept = {
                "concept_id": concept_id,
                "components": [left, right],
                "shared_observation_count": support,
                "example_indices": examples[(left, right)],
                "definition_candidate": f"Observed co-occurrence pattern of {left} and {right}.",
                "status": "candidate_concept",
                "verification_required": True,
            }
            if concept_id not in existing:
                self.kernel._append("concept_candidate_created", concept, "PECP")
                concepts.append(concept)
        return {
            "status": "concept_candidates_created" if concepts else "no_new_concepts",
            "concepts": concepts,
            "observations_analysed": len(feature_sets),
            "conceptual_novelty": "candidate_composition_only; novelty and explanatory value require independent assessment",
        }

    def theorize(self, *, minimum_support: int = 3) -> dict:
        if not 2 <= minimum_support <= 100:
            raise ValueError("minimum_support_out_of_range")
        episodes = self.kernel.episodes(limit=2_000)
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for episode in episodes:
            context = episode.get("context", {})
            features = sorted(set(_tokens(_dump(context))))[:20]
            for feature in features:
                groups[(episode["task_family"], feature)].append(episode)
        existing = {
            event.get("payload", {}).get("theory_id")
            for event in self.kernel.read_events()
            if event.get("event_type") == "theory_candidate_created"
        }
        theories = []
        for (family, feature), items in groups.items():
            if len(items) < minimum_support:
                continue
            outcomes = Counter(str(item.get("action")) for item in items)
            action, count = outcomes.most_common(1)[0]
            precision = count / len(items)
            if precision < 0.7:
                continue
            support_ids = [item["episode_id"] for item in items]
            theory_id = _hash({"family": family, "feature": feature, "action": action, "ids": support_ids})[:24]
            if theory_id in existing:
                continue
            theory = {
                "theory_id": theory_id,
                "domain": family,
                "hypothesis": f"Within task family '{family}', context feature '{feature}' is associated with action '{action}'.",
                "prediction": f"On later examples in '{family}' containing '{feature}', '{action}' will be observed more often than alternatives.",
                "counterexample_condition": f"A held-out matching case selects an alternative action, or association falls below the frozen baseline.",
                "alternative_explanations": ["confounding context feature", "sampling bias", "temporal drift"],
                "support_episode_ids": support_ids,
                "observed_precision": round(precision, 4),
                "status": "unverified_theory_candidate",
                "required_validation": "chronological holdout and counterexample search",
            }
            self.kernel._append("theory_candidate_created", theory, "PECP")
            theories.append(theory)
        return {"status": "theory_candidates_created" if theories else "no_supported_theory", "theories": theories}


class StrategicController:
    """Long-horizon, resource-constrained multi-objective goal arbitration."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    @staticmethod
    def plan_objectives(
        objectives: list[dict],
        *,
        resource_budget: float = 1.0,
        horizon: str = "long_term",
        blocked_constraints: list[str] | None = None,
        max_selected: int = 20,
    ) -> dict:
        if (isinstance(resource_budget, bool) or not math.isfinite(resource_budget) or
            not 0 <= resource_budget <= 1_000_000 or not 1 <= max_selected <= 64):
            raise ValueError("planning_limit")
        blocked = set(blocked_constraints or [])
        candidates = []
        for objective in objectives[:256]:
            if not isinstance(objective, dict) or not str(objective.get("id", "")).strip():
                continue
            violations = sorted(set(objective.get("constraints", [])) & blocked)
            if violations or objective.get("governance_violations"):
                candidates.append({"id": objective["id"], "status": "rejected", "reasons": violations or objective["governance_violations"]})
                continue
            try:
                fields = {
                    key: float(objective.get(key, default))
                    for key, default in (("priority", 0.5), ("urgency", 0.5), ("impact", 0.5),
                                         ("confidence", 0.5), ("risk", 0.0), ("cost", 0.0))
                }
                synergy = float(objective.get("synergy", 0.0))
                duration = float(objective.get("estimated_duration", 0.0))
            except (TypeError, ValueError, OverflowError):
                candidates.append({"id": objective["id"], "status": "rejected", "reasons": ["invalid_objective_metrics"]})
                continue
            if (any(not math.isfinite(v) for v in fields.values()) or
                any(not 0 <= fields[k] <= 1 for k in ("priority", "urgency", "impact", "confidence", "risk")) or
                fields["cost"] < 0 or not math.isfinite(duration) or duration < 0 or
                not math.isfinite(synergy) or not 0 <= synergy <= 1):
                candidates.append({"id": objective["id"], "status": "rejected", "reasons": ["invalid_objective_metrics"]})
                continue
            dependencies = objective.get("depends_on", [])
            if not isinstance(dependencies, list) or any(not isinstance(dep, str) or not dep for dep in dependencies):
                candidates.append({"id": objective["id"], "status": "rejected", "reasons": ["invalid_dependencies"]})
                continue
            score = (
                0.22 * fields["priority"] + 0.18 * fields["urgency"] +
                0.22 * fields["impact"] + 0.16 * fields["confidence"] +
                0.12 * synergy - 0.24 * fields["risk"]
            )
            candidates.append({
                "id": str(objective["id"]),
                "status": "eligible",
                "score": round(score, 5),
                "cost": fields["cost"],
                "depends_on": dependencies,
                "milestone": str(objective.get("milestone", ""))[:240],
                "deadline": str(objective.get("deadline", ""))[:80],
                "estimated_duration": duration,
                "metrics": fields,
                "horizon": horizon,
                "reason": "multi-objective score with hard constraints applied first",
            })
        eligible = {item["id"]: item for item in candidates if item["status"] == "eligible"}
        selected: list[str] = []
        spent = 0.0
        rejected: dict[str, str] = {}
        # Greedy selection with dependency closure. Recalculate closure cost per candidate.
        for item in sorted(eligible.values(), key=lambda x: (-x["score"], x["id"])):
            if item["id"] in selected or item["id"] in rejected:
                continue
            closure: list[str] = []
            visiting: set[str] = set()

            def visit(node: str):
                if node in selected or node in closure:
                    return
                if node in visiting:
                    raise ValueError("objective_dependency_cycle")
                if node not in eligible:
                    raise KeyError("dependency_unavailable:" + node)
                visiting.add(node)
                for dependency in eligible[node]["depends_on"]:
                    visit(dependency)
                visiting.remove(node)
                closure.append(node)

            try:
                visit(item["id"])
            except (ValueError, KeyError) as exc:
                rejected[item["id"]] = str(exc)
                continue
            additional_cost = sum(eligible[node]["cost"] for node in closure)
            new_nodes = [node for node in closure if node not in selected]
            if spent + additional_cost > resource_budget:
                rejected[item["id"]] = "resource_budget_exceeded"
                continue
            if len(selected) + len(new_nodes) > max_selected:
                rejected[item["id"]] = "selection_limit_exceeded"
                continue
            for node in new_nodes:
                selected.append(node)
                spent += eligible[node]["cost"]
        for item in candidates:
            if item["status"] == "eligible":
                item["status"] = "selected" if item["id"] in selected else "deferred"
                if item["id"] in rejected:
                    item["reason"] = rejected[item["id"]]
        position = {name: index for index, name in enumerate(selected)}
        selected.sort(key=lambda name: position[name])
        return {
            "status": "planned" if selected else "deferred",
            "horizon": horizon,
            "selected_objective_ids": selected[:max_selected],
            "resource_budget": resource_budget,
            "resource_spent": round(spent, 5),
            "evaluations": candidates,
            "arbitration": "hard_constraints_then_dependency_closure_then_multi_objective_priority",
        }

    def record_forecast(self, forecast_id: str, probability: float, *, domain: str, evidence_refs: list[str] | None = None) -> dict:
        if (not isinstance(forecast_id, str) or not forecast_id.strip() or
            not isinstance(domain, str) or not domain.strip() or isinstance(probability, bool) or
            not isinstance(probability, (int, float)) or not math.isfinite(probability) or
            not 0 <= probability <= 1):
            raise ValueError("invalid_forecast")
        if _latest_event(self.kernel, "forecast_created", key="forecast_id", value=forecast_id):
            raise ValueError("forecast_id_already_exists")
        if evidence_refs is not None and not isinstance(evidence_refs, list):
            raise ValueError("forecast_evidence_refs_must_be_list")
        refs = list(evidence_refs or [])
        if any(not _valid_ref(ref) for ref in refs):
            raise ValueError("forecast_evidence_reference_invalid")
        payload = {"forecast_id": forecast_id, "probability": probability, "domain": domain,
                   "evidence_refs": refs, "status": "pending"}
        self.kernel._append("forecast_created", payload, "PECP")
        return payload

    def resolve_forecast(self, forecast_id: str, outcome: bool, *, outcome_ref: str) -> dict:
        forecast = _latest_event(self.kernel, "forecast_created", key="forecast_id", value=forecast_id)
        if not forecast:
            raise KeyError(forecast_id)
        if not isinstance(outcome, bool):
            raise ValueError("forecast_outcome_must_be_boolean")
        if not _valid_ref(outcome_ref):
            raise ValueError("outcome_requires_traceable_reference")
        if _latest_event(self.kernel, "forecast_resolved", key="forecast_id", value=forecast_id):
            raise ValueError("forecast_already_resolved")
        payload = {"forecast_id": forecast_id, "outcome": bool(outcome), "outcome_ref": outcome_ref}
        self.kernel._append("forecast_resolved", payload, "PECP")
        return payload

    def calibration_report(self) -> dict:
        created = {
            event["payload"]["forecast_id"]: event["payload"]
            for event in self.kernel.read_events() if event.get("event_type") == "forecast_created"
        }
        resolved = {
            event["payload"]["forecast_id"]: event["payload"]
            for event in self.kernel.read_events() if event.get("event_type") == "forecast_resolved"
        }
        joined = [
            (created[key], resolved[key])
            for key in created.keys() & resolved.keys()
        ]
        if not joined:
            return {"resolved_forecasts": 0, "brier_score": None, "expected_calibration_error": None, "status": "insufficient_data"}
        brier = sum((item[0]["probability"] - float(item[1]["outcome"])) ** 2 for item in joined) / len(joined)
        bins = []
        ece = 0.0
        for lower in (0.0, 0.2, 0.4, 0.6, 0.8):
            upper = lower + 0.2
            group = [(c, r) for c, r in joined if lower <= c["probability"] < upper or (upper == 1.0 and c["probability"] == 1.0)]
            if not group:
                continue
            confidence = sum(c["probability"] for c, _ in group) / len(group)
            accuracy = sum(bool(r["outcome"]) for _, r in group) / len(group)
            ece += len(group) / len(joined) * abs(confidence - accuracy)
            bins.append({"range": [lower, upper], "count": len(group), "mean_confidence": round(confidence, 4), "observed_frequency": round(accuracy, 4)})
        return {
            "resolved_forecasts": len(joined),
            "brier_score": round(brier, 6),
            "expected_calibration_error": round(ece, 6),
            "bins": bins,
            "status": "measured_domain_limited_calibration",
            "interpretation": "Lower Brier score and ECE indicate better calibration on recorded resolved forecasts; not a universal reliability guarantee.",
        }


class PersistentSelfModel:
    """Persistent first-person operational perspective and internal-state consistency model."""

    IDENTITY = "PECP"
    ALLOWED_STATE_FIELDS = {
        "current_focus", "current_objective", "active_plan", "attention_targets",
        "resource_state", "uncertainty_state", "affect_appraisal", "faculty_state", "last_observation",
    }

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    def latest(self) -> dict:
        return _latest_event(self.kernel, "self_model_updated") or {
            "version": 0,
            "identity": self.IDENTITY,
            "mission": "Continuously generate, evaluate, govern and integrate justified knowledge and capabilities.",
            "state": {},
            "principles": [
                "Emergence and governance are inseparable.",
                "Evidence outranks unsupported confidence.",
                "Unknowns remain explicitly unknown.",
                "Operational self-representation is not proof of consciousness.",
            ],
            "perspective": {"frame": "first_person_operational", "self_boundary": "PECP runtime and its audited state"},
        }

    def update(self, state: dict, *, mission: str | None = None) -> dict:
        if not isinstance(state, dict) or set(state) - self.ALLOWED_STATE_FIELDS:
            raise ValueError("self_state_contains_unsupported_fields")
        encoded = _dump(state)
        if len(encoded) > 12_000:
            raise ValueError("self_state_size_limit")
        previous = self.latest()
        version = int(previous.get("version", 0)) + 1
        next_model = {
            "version": version,
            "identity": self.IDENTITY,
            "mission": str(mission or previous["mission"])[:1_000],
            "state": state,
            "principles": previous["principles"],
            "perspective": {
                "frame": "first_person_operational",
                "self_boundary": "PECP runtime, controlled memory and audited internal processes",
                "environment_boundary": "observations and tools outside PECP's owned state",
                "attended_object": state.get("current_focus"),
            },
            "continuity_hash": _hash({"previous": previous.get("continuity_hash", "genesis"), "version": version, "state": state}),
        }
        check = self.check_consistency(next_model, previous)
        if not check["consistent"]:
            raise ValueError("self_model_consistency_failed:" + ",".join(check["violations"]))
        self.kernel._append("self_model_updated", next_model, "PECP")
        return {"model": next_model, "consistency": check}

    def check_consistency(self, current: dict | None = None, previous: dict | None = None) -> dict:
        model = current or self.latest()
        previous = previous or {}
        violations = []
        if model.get("identity") != self.IDENTITY:
            violations.append("identity_invariant_broken")
        if not isinstance(model.get("version"), int) or model["version"] < 0:
            violations.append("invalid_version")
        if not isinstance(model.get("state"), dict) or set(model.get("state", {})) - self.ALLOWED_STATE_FIELDS:
            violations.append("invalid_state_schema")
        if previous and model.get("version") != previous.get("version", 0) + 1:
            violations.append("version_discontinuity")
        if not model.get("mission"):
            violations.append("mission_missing")
        if len(model.get("principles", [])) < 3:
            violations.append("governing_principles_missing")
        return {
            "consistent": not violations,
            "violations": violations,
            "identity_stable": model.get("identity") == self.IDENTITY,
            "version_contiguous": not previous or model.get("version") == previous.get("version", 0) + 1,
            "consciousness_established": False,
        }

    def revise_belief(self, belief_id: str, old_position: str, new_position: str, *, evidence_refs: list[str], reason: str) -> dict:
        if (not isinstance(belief_id, str) or not belief_id.strip() or
            not isinstance(old_position, str) or not isinstance(new_position, str) or not new_position.strip() or
            not isinstance(reason, str) or not reason.strip()):
            raise ValueError("belief_revision_fields_required")
        if not isinstance(evidence_refs, list) or any(not _valid_ref(ref) for ref in evidence_refs) or not evidence_refs:
            raise ValueError("belief_revision_requires_traceable_evidence")
        prior = _latest_event(self.kernel, "self_belief_revision", key="belief_id", value=belief_id)
        payload = {
            "belief_id": belief_id,
            "revision": int(prior.get("revision", 0) + 1) if prior else 1,
            "previous_position": old_position,
            "new_position": new_position,
            "evidence_refs": evidence_refs[:20],
            "reason": reason[:1_000],
            "status": "revised_hypothesis_pending_independent_validation",
        }
        self.kernel._append("self_belief_revision", payload, "PECP")
        return payload

    def introspect(self) -> dict:
        model = self.latest()
        integrity = self.kernel.verify_journal()
        return {
            "identity": model["identity"],
            "version": model["version"],
            "mission": model["mission"],
            "internal_state": model["state"],
            "perspective": model["perspective"],
            "consistency": self.check_consistency(model),
            "continuity": {
                "journal_integrity": integrity.get("valid", False),
                "journal_event_count": integrity.get("events", 0),
                "last_event_hash": integrity.get("last_hash"),
            },
            "subjectivity_model": {
                "type": "functional_first_person_state_representation",
                "self_environment_distinction": True,
                "ongoing_state_continuity": True,
                "phenomenal_experience": "not established by this computational model",
            },
        }
