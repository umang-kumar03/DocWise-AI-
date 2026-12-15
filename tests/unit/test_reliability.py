import pymupdf
import pytest

from docwise.citations.verify import verify_citations
from docwise.generation.llm import MockLLM
from docwise.pipeline.engine import DocWiseEngine
from docwise.reasoning.claims import amounts, operand_supported
from docwise.reasoning.numeric import CalculationError, Operand, calculate, parse_quantity
from docwise.storage.workspace import Workspace
from docwise.types import Chunk, RetrievedChunk


def test_scientific():
    assert parse_quantity("1.6e-5").value == pytest.approx(0.000016)
    assert next(amounts("€3.25E+6")).supports(next(amounts("EUR 3.25 million")))
    assert not next(amounts("1.5e-2")).supports(next(amounts("1.5%")))


def test_currency_and_scale():
    with pytest.raises(CalculationError):
        calculate("sum", [Operand("cost", 3, "GBP"), Operand("fees", 2, "EUR")])
    v = calculate("sum", [Operand("cost", 3, "GBP million"), Operand("fees", 2, "GBP thousand")])
    assert v.result == 3002000 and v.result_unit == "gbp"


def test_unknown_row_cross_binding():
    text = "Water usage | 2020: 420 | 2021: 80\nEnergy usage | 2020: 80 | 2021: 200"
    ev = [RetrievedChunk(Chunk("c", "d", "audit.pdf", text, 1, 1), 1, 1)]
    assert not operand_supported(80, "", text, "Water usage 2020")
    assert operand_supported(420, "", text, "Water usage 2020")
    assert verify_citations("Water usage was 80 in 2020 [S1].", ev).sentence_support[0]["missing_numbers"] == ["80"]


@pytest.fixture()
def statement(isolated_settings, monkeypatch):
    from docwise.config import reset_settings_cache

    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    reset_settings_cache()
    with pymupdf.open() as pdf:
        p = pdf.new_page()
        for i, row in enumerate(
            [
                ["Nimbus Corp"],
                ["Statements of Operations"],
                ["(in thousands)"],
                ["", "2021", "2020"],
                ["Total net sales", "$150", "$120"],
                ["Operating income", "60", "50"],
                ["Shipping fees", "(12)", "(5)"],
                ["Facility rent", "64", "88"],
            ]
        ):
            for x, value in zip([52, 300, 412], row):
                p.insert_text((x, 60 + 18 * i), value)
        ws = Workspace()
        ws.add_pdf(pdf.tobytes(), "company.pdf")
    return DocWiseEngine(ws, MockLLM(), use_reranker=False)


@pytest.mark.parametrize(
    "query,reference",
    [
        ("What was Nimbus's operating profit for FY2021?", "$60 thousand"),
        ("How much was facility rent in 2020?", "$88 thousand"),
        ("What were shipping fees in 2021?", "$-12 thousand"),
        ("Calculate facility rent growth from 2020 to 2021.", "-27.27%"),
        ("Calculate the average of operating income between 2020 and 2021", "$55 thousand"),
        ("Calculate sum of facility rent in 2020 and 2021", "$152 thousand"),
        ("Calculate change in operating income from 2020 to 2021", "$10 thousand"),
    ],
)
def test_unlisted_metrics(statement, query, reference):
    a = statement.ask(query)
    assert reference in a.answer and a.citations[0].page_start == 1
    assert not statement.llm.calls
    if a.calculation:
        assert a.calculation["verified_operands"]


def test_multi_step_with_provenance():
    from docwise.reasoning.numeric import calculate_steps

    evidence = {"S1": "Income $100", "S2": "Expenses $40"}
    operands = [Operand("Income", 100, "$", "S1"), Operand("Expense", 40, "$", "S2")]
    steps = [dict(operation="difference", inputs=[1, 0]), dict(operation="profit_margin", inputs=[2, 0])]
    result = calculate_steps(operands, steps, evidence)
    assert result.result == 60 and result.verified_operands and "→" in result.calculation
    assert [o.source_id for o in result.operands] == ["S1", "S2"]
    with pytest.raises(CalculationError):
        calculate_steps(operands, steps, {"S1": "Income $100"})
    with pytest.raises(CalculationError):
        calculate_steps(operands, [dict(operation="sum", inputs=[0, 1, 2])], evidence)
