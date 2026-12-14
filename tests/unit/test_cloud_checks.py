import io

import pytest

from scripts import download_datasets, run_limited_eval
from docwise.generation.llm import LLMError


def test_incomplete_download_is_never_reused(tmp_path, monkeypatch):
    def download(*args, **kwargs):
        r = io.BytesIO(b"short")
        r.headers = {"Content-Length": "9"}
        return r

    monkeypatch.setattr(download_datasets.urllib.request, "urlopen", download)
    with pytest.raises(IOError, match="Incomplete"):
        download_datasets.fetch("https://example.org/data.json", tmp_path)
    assert not (tmp_path / "data.json").exists()


def test_meter_records_only_permitted_attempts(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCWISE_SESSION_CALLS", "1")
    monkeypatch.setattr("docwise.generation.llm._daily_usage", {})
    obj = run_limited_eval.Metered.__new__(run_limited_eval.Metered)
    obj.ledger = tmp_path / "attempts.txt"
    obj.attempts = 0
    obj._reserve_attempt()
    with pytest.raises(LLMError):
        obj._reserve_attempt()
    assert obj.ledger.read_text() == "attempt\n"


def test_budget_checked_before_client_creation(tmp_path, monkeypatch):
    (tmp_path / "attempts.txt").write_text("attempt\nattempt\n")
    monkeypatch.setattr(run_limited_eval.sys, "argv", ["eval", "--output", str(tmp_path), "--max-attempts", "2"])
    with pytest.raises(SystemExit, match="exhausted"):
        run_limited_eval.run()


@pytest.mark.parametrize("texts", [["scholarship eligibility"], ["scholarship eligibility", "parking"]])
def test_small_keyword_index(texts):
    import numpy as np
    from docwise.indexing.indexes import BM25Index
    index = BM25Index(texts)
    assert index.search("scholarship", 2)[0][0] == 0
    assert not index.search("carrots", 2)
    assert not index.search("scholarship", 2, np.zeros(len(texts), dtype=bool))


def test_pilot_keeps_errors_separate_and_pairs_only_sent_images():
    from scripts.summarize_limited_eval import report
    base = dict(arm="adaptive", answerable=True, status="answered", images=1, page_hit=True, f1=0.5)
    rows = [
        dict(base, question_id="rw_1"), dict(base, question_id="rw_1", arm="text", images=0),
        dict(base, question_id="rw_2", images=0), dict(base, question_id="rw_2", arm="text", images=0),
        dict(base, question_id="rw_3", status="error", answerable=False),
        dict(base, question_id="rw_4", status="insufficient_evidence", images=0, f1=0, page_hit=False),
    ]
    out = report(rows)
    assert out["actual_image_pairs"]["n"] == 1
    assert out["rw_"]["errors"] == 1 and out["rw_"]["unanswerable_completed"] == 0
    assert out["rw_"]["false_refusals"] == 1 and out["rw_"]["page_hits"] == 2
