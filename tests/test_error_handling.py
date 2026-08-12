"""
tests/test_error_handling.py
-----------------------------
Automated unit tests for error handling and logging (Task 4 requirements).
"""

import json
from unittest import mock
import pytest

from src.tools import search_meeting_notes, _get_openai_client

search_meeting_notes_fn = getattr(search_meeting_notes, "__wrapped__", search_meeting_notes)


def test_missing_api_key_raises_and_logs(caplog):
    """Verify missing GEMINI_API_KEY raises RuntimeError and logs error."""
    with mock.patch.dict("os.environ", {}, clear=True):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
            _get_openai_client()
        assert any("GEMINI_API_KEY environment variable is missing" in record.message for record in caplog.records)


def test_malformed_meeting_notes_json(tmp_path, caplog):
    """Verify malformed meeting_notes.json is caught gracefully and logged."""
    bad_json_file = tmp_path / "meeting_notes.json"
    bad_json_file.write_text("{ malformed json ...")

    with mock.patch("src.tools.MEETINGS_PATH", str(bad_json_file)):
        res = search_meeting_notes_fn("any query")
        assert "malformed JSON" in res
        assert any("Malformed JSON in meeting_notes.json" in record.message for record in caplog.records)


def test_missing_meeting_notes_file(tmp_path, caplog):
    """Verify missing meeting_notes.json is caught gracefully and logged."""
    missing_file = tmp_path / "non_existent.json"

    with mock.patch("src.tools.MEETINGS_PATH", str(missing_file)):
        res = search_meeting_notes_fn("any query")
        assert "Meeting notes database not found" in res
        assert any("Meeting notes file missing" in record.message for record in caplog.records)
