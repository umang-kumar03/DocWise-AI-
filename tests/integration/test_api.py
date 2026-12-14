"""FastAPI integration tests (TestClient, real retrieval models, mocked LLM provider)."""
import time

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.models


@pytest.fixture()
def client(isolated_settings):
    from backend.main import app

    return TestClient(app)


def _wait(c, h, doc_id, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        r = c.get(f"/api/v1/documents/{doc_id}", headers=h).json()
        if r["status"] in ("indexed", "failed"):
            return r
        time.sleep(0.3)
    raise TimeoutError


def test_api_end_to_end(client, pdfs):
    h = {"X-Workspace-Id": "apitest01"}
    assert client.get("/api/v1/health").json()["status"] == "ok"
    r = client.post("/api/v1/documents", headers=h,
                    files=[("files", ("report.pdf", pdfs["annual_report"].read_bytes(), "application/pdf"))])
    assert r.status_code == 202 and "x-request-id" in r.headers
    doc_id = r.json()[0]["doc_id"]
    assert _wait(client, h, doc_id)["status"] == "indexed"
    assert len(client.get("/api/v1/documents", headers=h).json()) == 1
    ans = client.post("/api/v1/ask", headers=h, json={"question": "What was the revenue in 2025?"}).json()
    assert ans["status"] in ("answered", "insufficient_evidence") and "llm" in ans
    ev = client.post("/api/v1/evidence", headers=h, json={"query": "net profit", "k": 3}).json()
    assert len(ev["results"]) == 3
    tabs = client.get(f"/api/v1/documents/{doc_id}/tables", headers=h).json()
    assert tabs and tabs[0]["header"][0] == "Year"
    img = client.get(f"/api/v1/documents/{doc_id}/pages/3/image", headers=h)
    assert img.headers["content-type"] == "image/png"
    assert client.get("/api/v1/experiments").status_code == 200
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=h).json()["removed"] == doc_id
    assert client.get("/api/v1/documents", headers=h).json() == []


def test_api_rejects_bad_input(client, pdfs):
    h = {"X-Workspace-Id": "apitest02"}
    r = client.post("/api/v1/documents", headers=h,
                    files=[("files", ("x.pdf", pdfs["not_pdf"].read_bytes(), "application/pdf"))])
    assert r.status_code == 400 and r.json()["code"] == "not_a_pdf"
    assert client.get("/api/v1/documents").status_code == 422           # missing workspace header
    assert client.get("/api/v1/documents", headers={"X-Workspace-Id": "../etc"}).status_code == 400
    assert client.post("/api/v1/ask", headers=h, json={"question": ""}).status_code == 422
    assert client.delete("/api/v1/documents/doesnotexist", headers=h).status_code == 404


def test_api_session_isolation(client, pdfs):
    a, b = {"X-Workspace-Id": "isoA0001"}, {"X-Workspace-Id": "isoB0001"}
    doc = client.post("/api/v1/documents", headers=a,
                      files=[("files", ("e.pdf", pdfs["education"].read_bytes(), "application/pdf"))]).json()[0]
    _wait(client, a, doc["doc_id"])
    assert client.get("/api/v1/documents", headers=b).json() == []
    ev = client.post("/api/v1/evidence", headers=b, json={"query": "scholarship eligibility"}).json()
    assert ev["results"] == []
