import math

import pytest

from docwise.reasoning.numeric import (CalculationError, Operand, calculate, execute_finqa_program, numbers_in_text,
                                       parse_quantity, safe_arithmetic, value_in_evidence)


def test_revenue_growth_example_from_spec():
    ev = {"S1": "Revenue was Rs 100 crore in 2022 and Rs 240 crore in 2025."}
    r = calculate("percentage_change", [Operand("Revenue 2022", 100, "crore", "S1"), Operand("Revenue 2025", 240, "crore", "S1")], ev)
    assert r.result == pytest.approx(140.0)
    assert r.calculation == "((240 - 100) / 100) × 100 = 140%"
    assert r.verified_operands and r.result_unit == "%"


@pytest.mark.parametrize("op,vals,expected", [
    ("cagr", [100, 240, 3], ((240 / 100) ** (1 / 3) - 1) * 100), ("sum", [1, 2, 3.5], 6.5), ("average", [2, 4], 3),
    ("difference", [100, 240], 140), ("ratio", [48, 240], 0.2), ("profit_margin", [48, 240], 20.0),
    ("maximum", [3, 9, 1], 9), ("minimum", [3, 9, 1], 1), ("median", [1, 5, 3], 3), ("std_dev", [2, 4, 4, 4, 5, 5, 7, 9], 2.1380899),
])
def test_operations(op, vals, expected):
    r = calculate(op, [Operand(f"v{i}", v) for i, v in enumerate(vals)])
    assert r.result == pytest.approx(expected, rel=1e-6)
    assert not r.verified_operands  # no evidence supplied -> never marked verified


def test_unverified_operand_flagged():
    r = calculate("difference", [Operand("a", 100, source_id="S1"), Operand("b", 999, source_id="S1")], {"S1": "value 100 only"})
    assert not r.verified_operands and any("999" in w for w in r.warnings)


def test_unit_mismatch_rescaled_and_percent_mix_rejected():
    r = calculate("difference", [Operand("a", 1, "crore"), Operand("b", 20, "million")])
    assert r.result == pytest.approx(20e6 - 1e7) and r.warnings
    with pytest.raises(CalculationError):
        calculate("difference", [Operand("a", 5, "%"), Operand("b", 20, "million")])


@pytest.mark.parametrize("bad", [("percentage_change", [0, 5]), ("cagr", [-1, 5, 2]), ("ratio", [1, 0])])
def test_math_errors(bad):
    with pytest.raises(CalculationError):
        calculate(bad[0], [Operand(str(i), v) for i, v in enumerate(bad[1])])


def test_unknown_operation_and_bad_values():
    with pytest.raises(CalculationError):
        calculate("exec", [Operand("a", 1)])
    with pytest.raises(CalculationError):
        calculate("sum", [Operand("a", math.nan)])


def test_safe_arithmetic_blocks_code():
    assert safe_arithmetic("(1,240 - 1,000) / 1,000 * 100") == pytest.approx(24.0)
    for bad in ["__import__('os').system('ls')", "open('x')", "a + 1", "[1,2]", "2 ** 10", "(lambda: 1)()"]:
        with pytest.raises(CalculationError):
            safe_arithmetic(bad)


def test_number_parsing_and_evidence_check():
    q = parse_quantity("₹ 1,234.5 crore")
    assert q.value == 1234.5 and q.scale_word == "crore" and q.absolute == pytest.approx(1234.5e7)
    assert parse_quantity("growth of 12.5%").is_percent
    assert numbers_in_text("(1,200) and 3.5") == [-1200.0, 3.5]
    assert value_in_evidence(1200, "revenue of $1,200 million") and not value_in_evidence(1300, "revenue of $1,200")


def test_finqa_program_executor():
    assert execute_finqa_program("subtract(5829, 5735), divide(#0, 5735)") == pytest.approx(94 / 5735)
    table = [["", "2019", "2018"], ["revenue", "$ 100", "$ 50"]]
    assert execute_finqa_program("table_sum(revenue, none)", table) == 150
    assert execute_finqa_program("greater(5, 3)") == 1.0
