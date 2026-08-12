"""
tests/test_agents.py
---------------------
Tests verifying that each of the 6 agents in agents_def.py has the correct
tools, handoffs, and output schema wired.
"""

from unittest import mock
import pytest

# Mock GEMINI_API_KEY before importing agents_def if not present
with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test_key_for_offline_tests"}):
    from src.agents_def import (
        knowledge_search_agent,
        document_reader_agent,
        policy_expert_agent,
        meeting_memory_agent,
        knowledge_curator_agent,
        recommendation_agent,
        KnowledgeAnswer,
    )


def test_all_6_agents_exist_and_named():
    """Verify all 6 agents exist and have exact expected names."""
    agents = [
        knowledge_search_agent,
        document_reader_agent,
        policy_expert_agent,
        meeting_memory_agent,
        knowledge_curator_agent,
        recommendation_agent,
    ]
    names = [agent.name for agent in agents]
    assert names == [
        "Knowledge Search",
        "Document Reader",
        "Policy Expert",
        "Meeting Memory",
        "Knowledge Curator",
        "Recommendation Agent",
    ]


def test_knowledge_search_agent_handoffs():
    """Verify Knowledge Search agent routes to all 4 specialist agents."""
    assert len(knowledge_search_agent.handoffs) == 4


def test_document_reader_agent_wiring():
    """Verify Document Reader agent tools and handoff to Recommendation Agent."""
    tool_names = [t.name for t in document_reader_agent.tools]
    assert "search_documents" in tool_names
    assert "read_document" in tool_names
    assert len(document_reader_agent.handoffs) >= 1


def test_policy_expert_agent_wiring():
    """Verify Policy Expert agent tools and handoffs."""
    tool_names = [t.name for t in policy_expert_agent.tools]
    assert "search_documents" in tool_names
    assert "read_document" in tool_names
    assert len(policy_expert_agent.handoffs) >= 1


def test_meeting_memory_agent_wiring():
    """Verify Meeting Memory agent tools and handoffs."""
    tool_names = [t.name for t in meeting_memory_agent.tools]
    assert "search_meeting_notes" in tool_names
    assert len(meeting_memory_agent.handoffs) >= 1


def test_knowledge_curator_agent_wiring():
    """Verify Knowledge Curator agent tools and handoffs."""
    tool_names = [t.name for t in knowledge_curator_agent.tools]
    assert "check_document_freshness" in tool_names
    assert "flag_document_for_review" in tool_names
    assert len(knowledge_curator_agent.handoffs) >= 1


def test_recommendation_agent_output_schema():
    """Verify Recommendation Agent is configured with KnowledgeAnswer structured output."""
    assert recommendation_agent.output_type == KnowledgeAnswer
