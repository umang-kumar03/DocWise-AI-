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
