"""
tests/test_schema.py
---------------------
Tests verifying that the KnowledgeAnswer structured output schema validates
correctly on mocked responses.
"""

from unittest import mock
import pytest
from pydantic import ValidationError

with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test_key_for_offline_tests"}):
    from src.agents_def import KnowledgeAnswer


def test_knowledge_answer_valid():
    """Verify KnowledgeAnswer validates correctly with complete valid input data."""
    data = {
        "answer": "Expense reimbursement threshold is $500.",
        "sources": ["policy_expense_reimbursement.txt"],
        "confidence": "high",
        "related_recommendation": "Submit receipts via expense portal within 30 days.",
    }
    answer_obj = KnowledgeAnswer(**data)
    assert answer_obj.answer == "Expense reimbursement threshold is $500."
    assert answer_obj.sources == ["policy_expense_reimbursement.txt"]
    assert answer_obj.confidence == "high"
    assert answer_obj.related_recommendation == "Submit receipts via expense portal within 30 days."


def test_knowledge_answer_empty_sources():
    """Verify KnowledgeAnswer handles empty sources list."""
    data = {
        "answer": "No information found.",
        "sources": [],
        "confidence": "low",
        "related_recommendation": "None",
    }
    answer_obj = KnowledgeAnswer(**data)
    assert answer_obj.sources == []
    assert answer_obj.confidence == "low"


def test_knowledge_answer_missing_fields_raises_validation_error():
    """Verify KnowledgeAnswer raises ValidationError when required fields are missing."""
    invalid_data = {
        "answer": "Incomplete answer",
        # missing sources, confidence, related_recommendation
    }
    with pytest.raises(ValidationError):
        KnowledgeAnswer(**invalid_data)
