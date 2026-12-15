"""Safe numerical reasoning.

The LLM is never trusted with arithmetic and never allowed to run code. Instead it may only
*propose* a calculation plan (operation name + operands quoted from evidence). This module:

  1. validates the operation is one of the predefined OPERATIONS,
  2. validates each operand value actually occurs in the cited evidence text,
  3. checks unit consistency (crore vs million, % vs absolute) and rescales when needed,
  4. computes the result with plain Python and returns formula + substituted calculation.

A tiny AST-based evaluator (`safe_arithmetic`) that supports ONLY numbers, + - * / and
parentheses is provided for verifying benchmark derivations (TAT-QA); it rejects names,
calls, attributes, subscripts, comprehensions – anything that is not arithmetic.
"""
from __future__ import annotations

import ast
import math
import operator
import re
import statistics
from dataclasses import dataclass, field
from typing import Callable, Optional

from docwise.preprocessing.tables import SCALE_WORDS
from docwise.reasoning.claims import CURRENCY, MONEY, operand_supported


class CalculationError(ValueError):
    pass


# ----------------------------------------------------------------------------- operations
def _pct_change(old: float, new: float) -> float:
    if old == 0:
        raise CalculationError("percentage change undefined when the old value is 0")
    return (new - old) / abs(old) * 100


def _cagr(start: float, end: float, years: float) -> float:
    if start <= 0 or end <= 0 or years <= 0:
        raise CalculationError("CAGR needs positive start/end values and years > 0")
    return ((end / start) ** (1 / years) - 1) * 100


def _ratio(a: float, b: float) -> float:
    if b == 0:
        raise CalculationError("division by zero")
    return a / b


def _margin(profit: float, revenue: float) -> float:
    if revenue == 0:
        raise CalculationError("margin undefined for zero revenue")
    return profit / revenue * 100


@dataclass(frozen=True)
class Operation:
    name: str
    fn: Callable
    arity: Optional[int]          # None = variadic (>=1)
    formula: str                  # human-readable formula with placeholders
    result_unit: str              # "percent" | "same" | "ratio"


OPERATIONS: dict[str, Operation] = {
    "percentage_change": Operation("percentage_change", _pct_change, 2, "(({b} - {a}) / {a}) × 100", "percent"),
    "growth_rate": Operation("growth_rate", _pct_change, 2, "(({b} - {a}) / {a}) × 100", "percent"),
    "cagr": Operation("cagr", _cagr, 3, "(({b} / {a})^(1/{c}) - 1) × 100", "percent"),
    "difference": Operation("difference", lambda a, b: b - a, 2, "{b} - {a}", "same"),
    "sum": Operation("sum", lambda *x: math.fsum(x), None, " + ".join, "same"),
    "average": Operation("average", lambda *x: statistics.fmean(x), None, "mean", "same"),
    "ratio": Operation("ratio", _ratio, 2, "{a} / {b}", "ratio"),
    "profit_margin": Operation("profit_margin", _margin, 2, "({a} / {b}) × 100", "percent"),
    "maximum": Operation("maximum", lambda *x: max(x), None, "max", "same"),
    "minimum": Operation("minimum", lambda *x: min(x), None, "min", "same"),
    "median": Operation("median", lambda *x: statistics.median(x), None, "median", "same"),
    "std_dev": Operation("std_dev", lambda *x: statistics.stdev(x) if len(x) > 1 else 0.0, None, "sample std dev", "same"),
}


# ----------------------------------------------------------------------------- number parsing
_NUM_RE = re.compile(
    r"(?P<cur>[\$₹€£]|rs\.?|inr|usd)?\s*(?P<neg>\()?(?P<num>(?:-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?:[eE][+-]?\d{1,3})?)\)?"
    r"\s*(?P<pct>%|percent\b)?(?:\s*(?P<scale>thousand|lakhs?|lac|millions?|mn|crores?|cr|billions?|bn|trillion)\b)?",
    re.I,
)


@dataclass
class Quantity:
    value: float
    scale_word: str = ""
    is_percent: bool = False
    currency: str = ""
    raw: str = ""

    @property
    def absolute(self) -> float:
        return self.value * SCALE_WORDS.get(self.scale_word.lower(), 1.0) if self.scale_word else self.value


def parse_quantity(text: str) -> Optional[Quantity]:
    m = _NUM_RE.search(text or "")
    if not m:
        return None
    v = float(m.group("num").replace(",", ""))
    if m.group("neg"):
        v = -abs(v)
    return Quantity(value=v, scale_word=(m.group("scale") or "").lower(), is_percent=bool(m.group("pct")),
                    currency=(m.group("cur") or "").lower(), raw=m.group(0).strip())


def numbers_in_text(text: str) -> list[float]:
    out = []
    for m in _NUM_RE.finditer(text or ""):
        try:
            v = float(m.group("num").replace(",", ""))
        except ValueError:
            continue
        out.append(-abs(v) if m.group("neg") else v)
    return out


def value_in_evidence(value: float, evidence: str, rel_tol: float = 1e-6) -> bool:
    """True if `value` (as written, before scaling) appears among the numbers in `evidence`."""
    return any(math.isclose(value, n, rel_tol=rel_tol, abs_tol=1e-9)
               for n in numbers_in_text(evidence))


# ----------------------------------------------------------------------------- calculator
@dataclass
class Operand:
    label: str
    value: float
    unit: str = ""                 # e.g. "crore", "million", "%", "USD million"
    source_id: str = ""            # "S1" etc.
    verified: bool = False


@dataclass
class CalculationResult:
    operation: str
    operands: list[Operand]
    result: float
    result_unit: str
    formula: str
    calculation: str
    verified_operands: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "operation": self.operation, "result": self.result, "result_unit": self.result_unit,
            "formula": self.formula, "calculation": self.calculation, "verified_operands": self.verified_operands,
            "operands": [o.__dict__ for o in self.operands], "warnings": self.warnings,
        }


def _scale_of(unit: str) -> tuple[float, str]:
    u = (unit or "").lower()
    for w in sorted(SCALE_WORDS, key=len, reverse=True):
        if len(w) > 1 and re.search(rf"\b{w}\b", u):
            return SCALE_WORDS[w], w
    return 1.0, ""


def _fmt(x: float) -> str:
    if abs(x) >= 1e4 or x == int(x):
        return f"{x:,.0f}" if x == int(x) else f"{x:,.2f}"
    return f"{x:,.4g}" if abs(x) < 1 else f"{x:,.2f}"


def calculate(operation: str, operands: list[Operand], evidence: Optional[dict[str, str]] = None,
              years: Optional[float] = None) -> CalculationResult:
    """Run a predefined operation on validated operands.

    evidence: mapping source_id -> evidence text; when given, each operand must appear in its source.
    """
    op = OPERATIONS.get(operation)
    if op is None:
        raise CalculationError(f"unsupported operation {operation!r}; allowed: {sorted(OPERATIONS)}")
    if not operands:
        raise CalculationError("no operands")
    if op.arity is not None and op.name != "cagr" and len(operands) != op.arity:
        raise CalculationError(f"{operation} needs exactly {op.arity} operands, got {len(operands)}")
    warnings: list[str] = []
    for o in operands:
        if not isinstance(o.value, (int, float)) or math.isnan(o.value) or math.isinf(o.value):
            raise CalculationError(f"operand {o.label!r} is not a finite number")

    # verification against evidence
    all_ok = True
    if evidence is not None:
        for o in operands:
            src = evidence.get(o.source_id, "") if o.source_id else ""
            o.verified = operand_supported(o.value, o.unit, src, o.label)
            if not o.verified:
                all_ok = False
                warnings.append(f"value {o.value} for '{o.label}' was not found in cited evidence {o.source_id or ''}".strip())
    else:
        all_ok = False

    currencies = {CURRENCY.get(m[0].lower().rstrip("."), m[0].lower())
                  for o in operands if (m := re.search(rf"(?<!\w)(?:{MONEY})(?!\w)", o.unit, re.I))}
    if len(currencies) > 1:
        raise CalculationError("cannot combine different currencies without an exchange rate")
    # unit consistency
    pcts = {("%" in o.unit) or ("percent" in o.unit.lower()) for o in operands}
    if len(pcts) > 1 and op.result_unit != "ratio":
        raise CalculationError("cannot mix percentages and absolute values in one calculation")
    scales = [_scale_of(o.unit) for o in operands]
    values = [o.value for o in operands]
    if len({s[1] for s in scales}) > 1:
        # rescale everything to absolute units so e.g. 'crore' and 'million' are comparable
        values = [v * s[0] for v, s in zip(values, scales)]
        warnings.append("operands had different scales (" + ", ".join(s[1] or "units" for s in scales) +
                        "); converted to absolute values before calculating")

    if op.name == "cagr":
        if len(values) == 3:
            a, b, c = values
        elif len(values) == 2 and years:
            a, b, c = values[0], values[1], years
        else:
            raise CalculationError("cagr needs start, end and number of years")
        result = op.fn(a, b, c)
        names = {"a": _fmt(a), "b": _fmt(b), "c": _fmt(c)}
        calc = op.formula.format(**names)
    elif op.arity == 2:
        a, b = values
        result = op.fn(a, b)
        calc = op.formula.format(a=_fmt(a), b=_fmt(b))
    else:
        result = op.fn(*values)
        if op.name == "sum":
            calc = " + ".join(_fmt(v) for v in values)
        else:
            calc = f"{op.formula}(" + ", ".join(_fmt(v) for v in values) + ")"
    formula = op.formula if isinstance(op.formula, str) and "{" in op.formula else op.name
    labels = {"a": operands[0].label, "b": operands[1].label if len(operands) > 1 else "",
              "c": operands[2].label if len(operands) > 2 else "years"}
    if "{" in formula:
        formula = formula.format(**labels)
    unit = {"percent": "%", "ratio": "x"}.get(op.result_unit, operands[0].unit)
    if op.result_unit == "same" and len({s[1] for s in scales}) > 1:
        unit = next(iter(currencies), "")
    calc_str = f"{calc} = {_fmt(result)}{'%' if unit == '%' else ''}"
    return CalculationResult(operation=op.name, operands=operands, result=result, result_unit=unit,
                             formula=formula, calculation=calc_str, verified_operands=all_ok, warnings=warnings)


# ----------------------------------------------------------------------------- safe arithmetic
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_arithmetic(expr: str) -> float:
    """Evaluate +, -, *, / and parentheses over numeric literals ONLY. Anything else raises.

    Used to verify benchmark derivations such as "(1,234 - 1,000) / 1,000 * 100".
    """
    if len(expr) > 500:
        raise CalculationError("expression too long")
    cleaned = re.sub(r"(?<=\d),(?=\d{3})", "", expr).replace("%", "").replace("$", "").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(cleaned.strip(), mode="eval")
    except SyntaxError as e:
        raise CalculationError(f"not an arithmetic expression: {expr!r}") from e

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            right = ev(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise CalculationError("division by zero")
            return _BIN[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        raise CalculationError(f"disallowed syntax: {type(node).__name__}")

    return ev(tree)


# ----------------------------------------------------------------------------- FinQA DSL
def execute_finqa_program(program: str, table: Optional[list[list[str]]] = None) -> float:
    """Execute a FinQA-style program ("subtract(5829, 5735), divide(#0, 5735)") with predefined ops.

    Supports add/subtract/multiply/divide/greater/exp and table_sum/average/max/min. Returns float
    (greater -> 1.0/0.0). Used to validate this calculator against gold benchmark programs.
    """
    from docwise.preprocessing.tables import parse_number

    steps = re.findall(r"(\w+)\(([^()]*)\)", program)
    if not steps:
        raise CalculationError(f"unparseable program {program!r}")
    results: list[float] = []

    def arg(a: str) -> float:
        a = a.strip()
        if a.startswith("#"):
            return results[int(a[1:])]
        if a.startswith("const_"):
            c = a[6:]
            return -1.0 if c == "m1" else float(c)
        v = parse_number(a.replace("%", "")) if a else None
        if v is None:
            raise CalculationError(f"bad argument {a!r}")
        return v

    def row_values(name: str) -> list[float]:
        if not table:
            raise CalculationError("table op without table")
        for r in table:
            if r and r[0].strip().lower() == name.strip().lower():
                vals = [parse_number(c) for c in r[1:]]
                return [v for v in vals if v is not None]
        raise CalculationError(f"row {name!r} not found")

    for op, args in steps:
        parts = [x for x in args.split(",")]
        if op in {"add", "subtract", "multiply", "divide", "greater", "exp"}:
            a, b = arg(parts[0]), arg(parts[1])
            if op == "add":
                r = a + b
            elif op == "subtract":
                r = a - b
            elif op == "multiply":
                r = a * b
            elif op == "divide":
                if b == 0:
                    raise CalculationError("division by zero")
                r = a / b
            elif op == "greater":
                r = 1.0 if a > b else 0.0
            else:
                r = a ** b
        elif op.startswith("table_"):
            vals = row_values(",".join(parts[:-1]) if len(parts) > 1 and parts[-1].strip() == "none" else args)
            if not vals:
                raise CalculationError("empty table row")
            r = {"table_sum": sum(vals), "table_average": statistics.fmean(vals),
                 "table_max": max(vals), "table_min": min(vals)}[op]
        else:
            raise CalculationError(f"unknown op {op}")
        results.append(r)
    return results[-1]


def calculate_steps(operands: list[Operand], steps: list[dict], evidence: dict[str, str]) -> CalculationResult:
    """Execute a short acyclic plan of references, never arbitrary expressions."""
    if not isinstance(steps, list) or not 1 <= len(steps) <= 4 or not 1 <= len(operands) <= 12:
        raise CalculationError("invalid plan size")
    # Check every leaf before building any intermediate value.
    for op in operands:
        if not calculate("sum", [op], evidence=evidence).verified_operands:
            raise CalculationError("unverified source operand")
    pool = list(operands)
    ancestry = [{i} for i in range(len(pool))]
    trace, warnings = [], []
    for step in steps:
        if not isinstance(step, dict):
            raise CalculationError("expected a calculation step")
        refs = step.get("inputs")
        name = step.get("operation")
        if not isinstance(refs, list) or not 1 <= len(refs) <= 12 or any(
            type(i) is not int or i < 0 or i >= len(pool) for i in refs
        ):
            raise CalculationError("invalid operand reference")
        if name not in {"sum", "difference", "average", "percentage_change", "ratio", "profit_margin", "maximum", "minimum"}:
            raise CalculationError("unsupported composition")
        result = calculate(name, [pool[i] for i in refs])
        if not math.isfinite(result.result):
            raise CalculationError("non-finite intermediate")
        trace.append(result.calculation)
        warnings.extend(result.warnings)
        ancestry.append(set.union(*(ancestry[i] for i in refs)) | {len(pool)})
        pool.append(Operand(f"step {len(trace)}", result.result, result.result_unit))
    if len(ancestry[-1]) != len(pool):
        raise CalculationError("unused operands or disconnected steps")
    return CalculationResult("steps", operands, result.result, result.result_unit, result.formula,
                             " → ".join(trace), True, warnings)
