"""Safe AST-based arithmetic evaluator for QTO formulas.

Blueprint ``qto_formula`` strings are agent-authored. They are NEVER
passed through raw ``eval`` of the source text: each formula is parsed
once with ``ast.parse(..., mode="eval")`` and validated against a strict
expression allowlist.

Allowed:

* arithmetic operators, numeric constants, names
* ``min``, ``max``, ``abs``, ``round``, constant ``pi``
* ternary conditionals (``ast.IfExp``): ``x if c else y``
* comparisons: ``== != < <= > >= is is not``
* boolean ``and`` / ``or`` (so a ternary condition can be compound)
* ``None`` as a constant, so ``takeoff_alias if takeoff_alias is not None else geom_principal_length_m``

Anything else (attributes, subscripts, strings, lambdas, other calls)
is a structural impossibility. Every ``**`` is rewritten through a
float-power guard so ``9 ** 9 ** 9`` fails fast.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping

__all__ = ["FormulaError", "SafeFormulaEvaluator"]


class FormulaError(ValueError):
    """Raised for unsafe, unparsable, or non-evaluable formulas."""


_ALLOWED_FUNCTIONS: dict[str, object] = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "floor": math.floor,
}

CONSTANTS: dict[str, float] = {"pi": math.pi}

_ALLOWED_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)
_ALLOWED_CMPOPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)
_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Constant,
    ast.Call,
    ast.IfExp,
    ast.Compare,
    ast.BoolOp,
)


class _CompiledFormula:
    __slots__ = ("source", "tree", "free_names")

    def __init__(self, source: str, tree: ast.Expression, free_names: frozenset[str]):
        self.source = source
        self.tree = tree
        self.free_names = free_names


def _safe_pow(base: float, exponent: float) -> float:
    """Runtime-guarded power: Python ints would happily compute
    ``9 ** 9 ** 9`` as a 369-million-digit integer; ``math.pow`` works in
    floats and raises OverflowError immediately for out-of-range results."""
    try:
        return math.pow(base, exponent)
    except (OverflowError, ValueError) as exc:
        raise FormulaError(f"unsafe exponentiation: {exc}") from None


class _PowRewriter(ast.NodeTransformer):
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_safe_pow", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        return node


def _validate_node(node: ast.AST) -> None:
    if isinstance(node, ast.expr_context):
        return  # Load/Store pseudo-nodes, not syntax
    if isinstance(node, (ast.boolop, ast.cmpop, ast.operator, ast.unaryop)):
        return  # operator tokens are checked on their parent node
    if not isinstance(node, _ALLOWED_NODES):
        raise FormulaError(f"disallowed syntax element: {type(node).__name__}")
    if isinstance(node, ast.Constant):
        if node.value is None:
            return
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError(
                f"only numeric constants (or None) are allowed, got {type(node.value).__name__}"
            )
        return
    if isinstance(node, ast.Call):
        func = node.func
        if not isinstance(func, ast.Name) or func.id not in _ALLOWED_FUNCTIONS:
            described = (
                func.id if isinstance(func, ast.Name) else type(func).__name__
            )
            raise FormulaError(f"disallowed function call: {described}")
        if node.keywords:
            raise FormulaError("keyword arguments are not allowed in formulas")
        for arg in node.args:
            _validate_node(arg)
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise FormulaError(f"disallowed binary operator: {type(node.op).__name__}")
        _validate_node(node.left)
        _validate_node(node.right)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise FormulaError(f"disallowed unary operator: {type(node.op).__name__}")
        _validate_node(node.operand)
        return
    if isinstance(node, ast.IfExp):
        _validate_node(node.test)
        _validate_node(node.body)
        _validate_node(node.orelse)
        return
    if isinstance(node, ast.Compare):
        _validate_node(node.left)
        for op in node.ops:
            if not isinstance(op, _ALLOWED_CMPOPS):
                raise FormulaError(f"disallowed comparison: {type(op).__name__}")
        for comparator in node.comparators:
            _validate_node(comparator)
        return
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, _ALLOWED_BOOLOPS):
            raise FormulaError(f"disallowed boolean operator: {type(node.op).__name__}")
        for value in node.values:
            _validate_node(value)
        return
    for child in ast.iter_child_nodes(node):
        _validate_node(child)


def _collect_names(tree: ast.Expression) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
    return frozenset(names - _ALLOWED_FUNCTIONS.keys() - CONSTANTS.keys())


class SafeFormulaEvaluator:
    """Compile-once, evaluate-many sandboxed arithmetic."""

    def compile(self, formula: str) -> _CompiledFormula:
        if not isinstance(formula, str) or not formula.strip():
            raise FormulaError("empty formula")
        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError as exc:
            # Name the remedy: agents were seen live (2026-10-09) repeating a
            # source handle such as "kind:E1.P2" inside the expression ~200 times.
            raise FormulaError(
                f"syntax error: {exc.msg}; an expression holds only plain variable names"
                " (letters, digits, _), numbers and arithmetic; put any source handle in the"
                " inputs that define each name, never in the expression"
            ) from exc
        _validate_node(tree)
        free_names = _collect_names(tree)  # before rewrite: _safe_pow is not a free variable
        guarded = _PowRewriter().visit(tree)
        ast.fix_missing_locations(guarded)
        return _CompiledFormula(formula, guarded, free_names)

    def validate(self, formula: str) -> None:
        """Parse + allowlist-check without evaluating (raises FormulaError)."""
        self.compile(formula)

    def names(self, formula: str) -> set[str]:
        """Free variable names used by the formula (functions/pi excluded)."""
        return set(self.compile(formula).free_names)

    def evaluate(
        self,
        formula: str | _CompiledFormula,
        variables: Mapping[str, float | None],
    ) -> float:
        compiled = formula if isinstance(formula, _CompiledFormula) else self.compile(formula)
        for name in compiled.free_names:
            if name not in variables:
                raise FormulaError(f"missing variable: {name}")
        scope: dict[str, object] = dict(variables)
        scope.update(_ALLOWED_FUNCTIONS)
        scope.update(CONSTANTS)
        scope["_safe_pow"] = _safe_pow
        try:
            value = eval(  # noqa: S307 — AST-allowlisted expression tree, not raw text
                compile(compiled.tree, "<qto_formula>", "eval"),
                {"__builtins__": {}},
                scope,
            )
        except FormulaError:
            raise
        except ZeroDivisionError:
            raise FormulaError(f"division by zero: {compiled.source}") from None
        except OverflowError:
            raise FormulaError(f"arithmetic overflow: {compiled.source}") from None
        except TypeError as exc:
            raise FormulaError(
                f"evaluation failed (TypeError: {exc})"
            ) from exc
        except Exception as exc:  # anything else from a guarded expression
            raise FormulaError(
                f"evaluation failed ({type(exc).__name__}: {exc})"
            ) from exc
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FormulaError(f"formula did not yield a number: {compiled.source}")
        result = float(value)
        if not math.isfinite(result):
            raise FormulaError(f"non-finite result: {compiled.source}")
        return result
