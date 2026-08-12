# AI Enterprise Knowledge Manager

**Summer School '26 — OpenAI Agents SDK Capstone**
Project #9: AI Enterprise Knowledge Manager (Domain: Enterprise Knowledge)

A multi-agent system that answers employee questions over internal SOPs, policies,
project docs, and meeting notes — with sourced answers, freshness checks, and
proactive recommendations.

Built on the **real OpenAI Agents SDK** (`openai-agents` on PyPI), using **Google
Gemini** as the model backend via Gemini's OpenAI-compatible endpoint.

> Full Problem Analysis (business context, stakeholders, problem statement,
> objectives) is in [`Problem_Analysis.docx`](./Problem_Analysis.docx).

---

## 1. Multi-Agent Architecture

```mermaid
flowchart TD
    U[User Question] --> KS[Knowledge Search<br/>Orchestrator/Router]
    KS -->|SOP / how-to / project status| DR[Document Reader]
    KS -->|policy / compliance / expense| PE[Policy Expert]
    KS -->|"what did we decide about X"| MM[Meeting Memory]
    KS -->|doc audit / freshness| KC[Knowledge Curator]

    DR --> RA[Recommendation Agent<br/>Structured Final Answer]
    PE --> RA
    MM --> RA
    KC -->|flag_document_for_review<br/>requires HUMAN APPROVAL| RA

    RA --> ANS[Answer + Sources +<br/>Confidence + Recommendation]
```

| Agent | Role | Tools |
|---|---|---|
| **Knowledge Search** | Entry point; classifies intent and routes to the right specialist | none (router only) |
| **Document Reader** | Answers SOP / project-doc / "how do I" questions | `search_documents`, `read_document` |
| **Policy Expert** | Answers compliance/policy/expense/access questions with exact thresholds | `search_documents`, `read_document` |
| **Meeting Memory** | Recalls past meeting decisions and action items | `search_meeting_notes` |
| **Knowledge Curator** | Checks doc freshness, flags stale docs (write action, human-approved) | `check_document_freshness`, `flag_document_for_review` |
| **Recommendation Agent** | Synthesizes specialist findings into one structured final answer | none (synthesis only) |

**Handoff flow:** Knowledge Search classifies the question → hands off to one
specialist agent → that agent researches with its tools → hands off to the
Recommendation Agent → structured `KnowledgeAnswer` returned to the user.

---

## 2. Implementation checklist (assignment requirements)

- ✅ **6 specialised agents**: Knowledge Search, Document Reader, Policy Expert,
  Meeting Memory, Knowledge Curator, Recommendation Agent
- ✅ **5 tools**: `search_documents` (Gemini embeddings / RAG), `read_document`,
  `search_meeting_notes`, `check_document_freshness`, `flag_document_for_review`
- ✅ **Agent handoffs**: router → specialist → Recommendation Agent
- ✅ **Structured outputs**: `KnowledgeAnswer` pydantic model
  (`answer`, `sources`, `confidence`, `related_recommendation`)
- ✅ **Human approval**: `flag_document_for_review` requires explicit y/n approval
  before it writes to the curator log
- ✅ **RAG / knowledge retrieval**: semantic search via Gemini `gemini-embedding-001`,
  with a local disk cache (`data/.embeddings_cache.json`) so unchanged documents
  are never re-embedded
- ✅ **Session persistence**: `SQLiteSession` retains conversational context across
  follow-up questions in interactive mode, without breaking single-shot mode
- ✅ **Error handling & logging**: structured logging across `tools.py`/`main.py`;
  verified to gracefully recover from a live API 404 and auto-retry on a 429
  rate limit without crashing the session
- ✅ **Automated tests**: 16 pytest tests covering retrieval, freshness detection,
  agent/tool/handoff wiring, and structured-output validation — all run offline
  against mocked model calls

---

## 3. Setup

```bash
# 1. Clone this repo, then from the project root:
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
# If PowerShell blocks the activation script:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

pip install -r requirements.txt

# 2. Add your Gemini API key
cp .env.example .env
# edit .env and paste your key (get one free at https://aistudio.google.com/apikey)
```

`.env` should look like:
```
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.6-flash
AGENTS_TRACING=0
```

> **Model note:** Gemini model names are updated periodically by Google. This
> project currently targets `gemini-3.6-flash` (chat) and `gemini-embedding-001`
> (embeddings). If you get a `404 model not found`, check
> [ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models)
> for the current model name and update `.env` / `src/tools.py` accordingly.

## 4. Run

```bash
# Interactive mode (supports multi-turn follow-up questions)
python -m src.main

# Single question mode
python -m src.main "What is the two-level approval threshold for expenses?"

# Run tests
pytest -v
```

### Example questions (used in the demo video)
- "What is our expense approval threshold for a single purchase?"
- "And what about international travel?" *(follow-up — tests session memory)*
- "What did we decide about the Project Phoenix migration approach?"
- "Is our remote work policy outdated? Should it be flagged for review?"
  *(triggers the human-approval prompt)*
- "What access level do I need for the production database and how long does it take?"

---

## 5. Project structure

```
ai-knowledge-manager/
├── README.md
├── Problem_Analysis.docx      # business context, stakeholders, problem statement, objectives
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── docs/                    # 5 sample SOPs/policies/project docs
│   ├── meeting_notes.json       # 4 sample meeting records
│   ├── .embeddings_cache.json   # generated at runtime, gitignored
│   └── logs/curator_flags.json  # generated at runtime, gitignored
├── src/
│   ├── config.py                # Gemini <-> OpenAI Agents SDK wiring
│   ├── tools.py                  # 5 function_tools (retrieval, meetings, curator)
│   ├── agents_def.py             # 6 agents + handoffs + structured output schema
│   └── main.py                    # CLI loop, session handling, human-approval flow
└── tests/
    ├── test_tools.py
    ├── test_agents.py
    ├── test_schema.py
    └── test_error_handling.py
```

---

## 6. Notes on the Gemini ↔ OpenAI Agents SDK bridge

The assignment requires the **OpenAI Agents SDK**. This project satisfies that
literally — every agent, handoff, tool call, and structured output uses the real
`agents` package — while pointing model calls at Gemini's OpenAI-compatible
endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`) instead of
OpenAI's API. This is a supported, documented pattern: any OpenAI-compatible
endpoint can be swapped in via `OpenAIChatCompletionsModel`.
