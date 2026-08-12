"""
config.py
---------
Wires Google Gemini into the OpenAI Agents SDK.

The OpenAI Agents SDK expects an OpenAI-compatible client. Gemini exposes an
OpenAI-compatible endpoint, so instead of calling OpenAI directly, every Agent
in this project is pointed at Gemini's compatibility layer. This lets us use
the *real* OpenAI Agents SDK (required by the assignment) while reusing your
existing Gemini API key (same as your n8n Capstone project).

Required environment variable:
    GEMINI_API_KEY   -> your Gemini API key (https://aistudio.google.com/apikey)

Optional:
    GEMINI_MODEL     -> defaults to "gemini-2.5-flash"
"""

import os
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel, set_tracing_disabled

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def get_model_client() -> AsyncOpenAI:
    """Returns an AsyncOpenAI client pointed at Gemini's OpenAI-compatible endpoint."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Create a .env file (see .env.example) "
            "or export it in your shell before running the app."
        )
    return AsyncOpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)


def get_model() -> OpenAIChatCompletionsModel:
    """Returns a Model instance every Agent in this project should use."""
    return OpenAIChatCompletionsModel(
        model=DEFAULT_MODEL,
        openai_client=get_model_client(),
    )


def configure_sdk():
    """
    Call once at startup.
    Tracing is disabled by default because Agents SDK tracing tries to upload
    traces to OpenAI's dashboard using an OpenAI key we don't have (we're on
    Gemini). Set AGENTS_TRACING=1 in your environment if you *do* have an
    OpenAI key and want tracing.
    """
    if os.getenv("AGENTS_TRACING") != "1":
        set_tracing_disabled(True)
