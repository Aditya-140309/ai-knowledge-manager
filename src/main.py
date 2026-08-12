"""
main.py
-------
CLI entry point for the AI Enterprise Knowledge Manager.

Usage:
    python -m src.main                       # interactive chat loop
    python -m src.main "What is our expense approval threshold?"   # single question
"""

import os
import sys
import asyncio
import logging

from dotenv import load_dotenv

load_dotenv()

from agents import Runner
from agents.memory.sqlite_session import SQLiteSession
from .config import configure_sdk
from .agents_def import knowledge_search_agent, KnowledgeAnswer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ai_knowledge_manager")


async def handle_approvals(result, agent, session=None):
    """
    If a tool call needs human approval (e.g. flag_document_for_review),
    pause and ask the terminal user, then resume the run.
    """
    while result.interruptions:
        state = result.to_state()
        for interruption in result.interruptions:
            tool_name = interruption.raw_item.get("name", "unknown tool")
            args = interruption.raw_item.get("arguments", "{}")
            print(f"\n[HUMAN APPROVAL REQUIRED] Agent '{interruption.agent.name}' "
                  f"wants to call `{tool_name}` with args: {args}")
            choice = input("Approve? (y/n): ").strip().lower()
            if choice == "y":
                state.approve(interruption)
            else:
                state.reject(interruption, rejection_message="User denied this action.")
        result = await Runner.run(agent, state, session=session)
    return result


async def ask(question: str, session=None) -> KnowledgeAnswer:
    try:
        result = await Runner.run(knowledge_search_agent, question, session=session)
        result = await handle_approvals(result, knowledge_search_agent, session=session)
        return result.final_output_as(KnowledgeAnswer)
    except Exception as e:
        logger.error(f"Error during agent execution loop for query '{question}': {e}", exc_info=True)
        raise


def print_answer(answer: KnowledgeAnswer):
    print("\n" + "=" * 70)
    print("ANSWER:")
    print(answer.answer)
    print(f"\nSOURCES: {', '.join(answer.sources) if answer.sources else 'None'}")
    print(f"CONFIDENCE: {answer.confidence}")
    print(f"ALSO USEFUL: {answer.related_recommendation}")
    print("=" * 70 + "\n")


async def main():
    configure_sdk()
    if not os.getenv("GEMINI_API_KEY"):
        logger.error("GEMINI_API_KEY environment variable is missing.")

    if len(sys.argv) > 1:
        # Single-shot mode: python -m src.main "question here"
        question = " ".join(sys.argv[1:])
        try:
            answer = await ask(question)
            print_answer(answer)
        except Exception as e:
            logger.error(f"Unhandled error in single-shot mode: {e}")
            print(f"\n[ERROR] {e}\n")
        return

    # Interactive chat loop with Session persistence across turns
    session = SQLiteSession(session_id="cli_session")
    print("AI Enterprise Knowledge Manager (type 'exit' to quit)\n")
    while True:
        try:
            question = input("Ask a question: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            answer = await ask(question, session=session)
            print_answer(answer)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting session.")
            break
        except Exception as e:
            logger.error(f"Unhandled error in CLI loop: {e}")
            print(f"\n[ERROR] {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
