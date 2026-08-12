"""
agents_def.py
-------------
Defines the 6 specialised agents for the AI Enterprise Knowledge Manager and
wires up the handoff flow:

    Knowledge Search (orchestrator/router)
        -> Document Reader     (SOP / project doc lookup, RAG)
        -> Policy Expert       ("am I allowed to..." / compliance questions)
        -> Meeting Memory      ("what did we decide about..." questions)
        -> Knowledge Curator   (freshness checks, flags stale docs - human approval)
    All specialist agents can hand back to -> Recommendation Agent (final synthesis)
"""

from pydantic import BaseModel, Field
from agents import Agent, handoff

from .config import get_model
from .tools import (
    search_documents,
    read_document,
    search_meeting_notes,
    check_document_freshness,
    flag_document_for_review,
)


# ---------------------------------------------------------------------------
# Structured output schema for the final answer
# ---------------------------------------------------------------------------

class KnowledgeAnswer(BaseModel):
    answer: str = Field(description="Direct, complete answer to the user's question.")
    sources: list[str] = Field(
        description="Filenames or meeting IDs the answer was grounded in. Empty list if none."
    )
    confidence: str = Field(description="One of: high, medium, low.")
    related_recommendation: str = Field(
        description="One proactive, related piece of info the user didn't ask for but "
        "would likely find useful (or 'None' if nothing relevant)."
    )


# ---------------------------------------------------------------------------
# Model shared by every agent (Gemini via OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------

MODEL = get_model()


# ---------------------------------------------------------------------------
# Recommendation Agent -- final synthesis step, structured output
# ---------------------------------------------------------------------------

recommendation_agent = Agent(
    name="Recommendation Agent",
    model=MODEL,
    handoff_description="Synthesizes findings from specialist agents into one final answer.",
    instructions="""You are the Recommendation Agent for an internal Enterprise
Knowledge Manager. You receive research findings gathered by other agents
(Document Reader, Policy Expert, Meeting Memory, Knowledge Curator) via the
conversation history. Your job:

1. Synthesize everything into ONE direct, accurate answer to the user's original question.
2. List the specific sources (document filenames / meeting IDs) the answer relies on.
3. Rate your confidence (high/medium/low) based on how well-grounded the answer is.
4. Add ONE proactive related recommendation the user would find useful, even if
   they didn't ask for it (e.g. a related policy, an upcoming review, a stale
   document that affects their question).

If the gathered information doesn't actually answer the question, say so plainly
in `answer` and set confidence to 'low' rather than guessing.
""",
    output_type=KnowledgeAnswer,
)


# ---------------------------------------------------------------------------
# Specialist agents
# ---------------------------------------------------------------------------

document_reader_agent = Agent(
    name="Document Reader",
    model=MODEL,
    handoff_description="Finds and reads passages from SOPs and project documents.",
    instructions="""You are the Document Reader agent. You search the internal
knowledge base (SOPs, project docs) using the search_documents tool, and use
read_document if you need full context on a specific file. Once you have
enough information to answer the user's question, hand off to the
Recommendation Agent with your findings clearly summarized, including which
filenames you used.""",
    tools=[search_documents, read_document],
    handoffs=[recommendation_agent],
)

policy_expert_agent = Agent(
    name="Policy Expert",
    model=MODEL,
    handoff_description="Answers compliance and policy questions (expenses, access, approvals).",
    instructions="""You are the Policy Expert agent. You specialise in company
policies (expense reimbursement, access control, compliance rules). Use
search_documents (it also covers policy docs) and read_document for full
policy text when needed. Give precise, rule-based answers -- cite exact
thresholds/approval levels from the policy text. Once done, hand off to the
Recommendation Agent with your findings and the exact filenames used.""",
    tools=[search_documents, read_document],
    handoffs=[recommendation_agent],
)

meeting_memory_agent = Agent(
    name="Meeting Memory",
    model=MODEL,
    handoff_description="Recalls past meeting decisions and action items.",
    instructions="""You are the Meeting Memory agent. You answer "what did we
decide/discuss about X" questions using search_meeting_notes. Always report
the meeting ID and date your answer is based on. Once done, hand off to the
Recommendation Agent with your findings.""",
    tools=[search_meeting_notes],
    handoffs=[recommendation_agent],
)

knowledge_curator_agent = Agent(
    name="Knowledge Curator",
    model=MODEL,
    handoff_description="Checks document freshness and flags outdated documents for review.",
    instructions="""You are the Knowledge Curator agent. You maintain knowledge
base health. Use check_document_freshness to see which documents are stale.
If the user is asking about a topic AND the relevant document is stale, use
flag_document_for_review to formally flag it (this requires human approval --
that's expected and correct, do not treat the pause as an error). Then hand
off to the Recommendation Agent summarizing what you found, including
freshness status of any relevant documents.""",
    tools=[check_document_freshness, flag_document_for_review],
    handoffs=[recommendation_agent],
)


# ---------------------------------------------------------------------------
# Knowledge Search Agent -- top-level orchestrator / router
# ---------------------------------------------------------------------------

knowledge_search_agent = Agent(
    name="Knowledge Search",
    model=MODEL,
    instructions="""You are the Knowledge Search agent -- the entry point and
router for an internal Enterprise Knowledge Manager. A user will ask a
question. Classify it and hand off to the right specialist agent(s):

- General SOP / "how do I..." / project status questions -> Document Reader
- Policy / compliance / "am I allowed to" / expense / access questions -> Policy Expert
- "What did we decide/discuss about X" / past meeting questions -> Meeting Memory
- Questions about whether documentation is outdated, or explicit requests to
  review/audit the knowledge base -> Knowledge Curator

If a question spans multiple areas (e.g. "what's our remote work policy and
did we discuss changing it recently?"), hand off to the single specialist
that covers the PRIMARY intent first -- that agent will route to
Recommendation Agent, which produces the final answer.

Always hand off. Do not try to answer directly yourself.""",
    handoffs=[
        handoff(document_reader_agent),
        handoff(policy_expert_agent),
        handoff(meeting_memory_agent),
        handoff(knowledge_curator_agent),
    ],
)
