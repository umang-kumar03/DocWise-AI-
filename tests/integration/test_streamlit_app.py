"""Streamlit integration: render the app headlessly with streamlit.testing (no browser)."""
from pathlib import Path

import pytest

pytestmark = pytest.mark.models


def test_app_renders_empty_state(isolated_settings):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=120).run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Ask anything about your documents" in html
    assert any("New conversation" in b.label for b in at.button)


def test_app_chat_flow_with_document(isolated_settings, pdfs):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=180).run()
    client = at.session_state["client"]
    client.upload(pdfs["education"].read_bytes(), pdfs["education"].name)
    at.run()
    assert any("synthetic_education_notes.pdf" in c.label for c in at.checkbox)
    at.chat_input[0].set_value("What is the scholarship eligibility?").run()
    assert not at.exception
    assert any("85 percent" in m.value for m in at.markdown)
    # second turn re-renders the history (regression: invalid assistant avatar crashed the rerun)
    at.chat_input[0].set_value("And what is the attendance requirement?").run()
    assert not at.exception
    at.run()
    assert not at.exception
