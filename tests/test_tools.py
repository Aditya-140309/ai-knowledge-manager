"""
tests/test_tools.py
--------------------
Automated unit tests for tools.py (search_documents, check_document_freshness, etc.)
All external API calls are mocked so tests run offline and deterministically.
"""

import datetime
from unittest import mock
import pytest

from src.tools import (
    DocChunk,
    search_documents,
    check_document_freshness,
    read_document,
    search_meeting_notes,
)

# FunctionTool instances wrap functions under .__wrapped__ or via on_invoke_tool
search_documents_fn = getattr(search_documents, "__wrapped__", search_documents)
check_freshness_fn = getattr(check_document_freshness, "__wrapped__", check_document_freshness)


def test_search_documents_returns_relevant_results():
    """Verify search_documents returns relevant results for at least 3 known queries."""
    mock_chunks = [
        DocChunk(
            filename="policy_expense_reimbursement.txt",
            title="Expense Reimbursement Policy",
            text="Expense threshold for standard approvals is $500. Manager sign-off required above $500.",
        ),
        DocChunk(
            filename="policy_access_control.txt",
            title="Access Control Policy",
            text="Production database access requires 2FA and VP of Engineering approval.",
        ),
        DocChunk(
            filename="sop_remote_work.txt",
            title="Remote Work SOP",
            text="Core working hours for remote team members are 10 AM to 4 PM EST.",
        ),
    ]

    # Return a brand new empty dict on each call to prevent state leakage
    with mock.patch("src.tools._load_embeddings_cache", side_effect=lambda: {}), \
         mock.patch("src.tools._save_embeddings_cache"):

        # Known query 1: Expense reimbursement
        with mock.patch("src.tools._load_all_docs", return_value=mock_chunks), \
             mock.patch("src.tools._embed_texts", side_effect=[
                 [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # 3 doc embeddings
                 [[0.9, 0.1, 0.0]]  # Query 1 embedding
             ]):
            result1 = search_documents_fn("What is the expense reimbursement approval threshold?")
            assert "policy_expense_reimbursement.txt" in result1
            assert "Expense Reimbursement Policy" in result1

        # Known query 2: Access control
        with mock.patch("src.tools._load_all_docs", return_value=mock_chunks), \
             mock.patch("src.tools._embed_texts", side_effect=[
                 [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                 [[0.0, 0.95, 0.05]]  # Query 2 embedding
             ]):
            result2 = search_documents_fn("How do I request production database access?")
            assert "policy_access_control.txt" in result2
            assert "Access Control Policy" in result2

        # Known query 3: Remote work hours
        with mock.patch("src.tools._load_all_docs", return_value=mock_chunks), \
             mock.patch("src.tools._embed_texts", side_effect=[
                 [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                 [[0.0, 0.0, 0.99]]  # Query 3 embedding
             ]):
            result3 = search_documents_fn("What are the required core hours for working remotely?")
            assert "sop_remote_work.txt" in result3
            assert "Remote Work SOP" in result3


def test_search_documents_zero_docs():
    """Verify search_documents handles zero docs gracefully."""
    with mock.patch("src.tools._load_all_docs", return_value=[]):
        res = search_documents_fn("any query")
        assert res == "No documents found in the knowledge base."


def test_check_document_freshness():
    """Verify check_document_freshness correctly flags docs older than 180 days as STALE."""
    today = datetime.date(2026, 8, 1)
    old_date = (today - datetime.timedelta(days=200)).isoformat()  # > 180 days -> STALE
    recent_date = (today - datetime.timedelta(days=30)).isoformat()  # < 180 days -> current

    mock_dir = ["doc_old.txt", "doc_recent.txt"]

    def mock_meta(fname):
        if fname == "doc_old.txt":
            return {"filename": fname, "title": "Old SOP", "last_updated": old_date}
        return {"filename": fname, "title": "Recent SOP", "last_updated": recent_date}

    with mock.patch("os.listdir", return_value=mock_dir), \
         mock.patch("src.tools._read_meta", side_effect=mock_meta), \
         mock.patch("datetime.date", wraps=datetime.date) as mock_date:
        mock_date.today.return_value = today

        report = check_freshness_fn()

        assert "doc_old.txt" in report
        assert "STALE" in report
        assert "doc_recent.txt" in report
        assert "current" in report
