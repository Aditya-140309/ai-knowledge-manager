"""
tools.py
--------
All @function_tool definitions used by the agents. Five tools total:

1. search_documents        -> Document Reader (TF-IDF retrieval over data/docs)
2. read_document            -> Document Reader (fetch a full doc by filename)
3. search_meeting_notes     -> Meeting Memory (keyword search over meeting_notes.json)
4. check_document_freshness -> Knowledge Curator (flags stale docs)
5. flag_document_for_review -> Knowledge Curator (HUMAN APPROVAL required before
                                a document is marked stale/needs-update in the log)
"""

import os
import json
import datetime
import logging
import hashlib
from dataclasses import dataclass

from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

from agents import function_tool

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE_DIR, "data", "docs")
MEETINGS_PATH = os.path.join(BASE_DIR, "data", "meeting_notes.json")
CURATOR_LOG_PATH = os.path.join(BASE_DIR, "data", "logs", "curator_flags.json")
EMBEDDINGS_CACHE_PATH = os.path.join(BASE_DIR, "data", ".embeddings_cache.json")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
STALENESS_THRESHOLD_DAYS = 180


# ---------------------------------------------------------------------------
# Internal helpers (not exposed as tools)
# ---------------------------------------------------------------------------

@dataclass
class DocChunk:
    filename: str
    title: str
    text: str


def _get_openai_client() -> OpenAI:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable is missing.")
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Create a .env file (see .env.example) "
            "or export it in your shell before running the app."
        )
    return OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)


def _load_embeddings_cache() -> dict:
    if os.path.exists(EMBEDDINGS_CACHE_PATH):
        try:
            with open(EMBEDDINGS_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load embeddings cache from '{EMBEDDINGS_CACHE_PATH}': {e}")
            return {}
    return {}


def _save_embeddings_cache(cache: dict) -> None:
    try:
        os.makedirs(os.path.dirname(EMBEDDINGS_CACHE_PATH), exist_ok=True)
        with open(EMBEDDINGS_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save embeddings cache to '{EMBEDDINGS_CACHE_PATH}': {e}")


def _embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        client = _get_openai_client()
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        return [item.embedding for item in response.data]
    except Exception as e:
        logger.error(f"Embedding API call failed for model '{EMBEDDING_MODEL}': {e}", exc_info=True)
        raise


def _get_chunk_key(chunk: DocChunk) -> str:
    raw = f"{chunk.filename}:{chunk.text}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _get_doc_embeddings(chunks: list[DocChunk]) -> list[list[float]]:
    cache = _load_embeddings_cache()
    cached_chunks = cache.get("chunks", {})
    embeddings: list[list[float] | None] = [None] * len(chunks)
    uncached_indices = []
    uncached_texts = []

    for idx, chunk in enumerate(chunks):
        key = _get_chunk_key(chunk)
        if key in cached_chunks:
            embeddings[idx] = cached_chunks[key]["embedding"]
        else:
            uncached_indices.append(idx)
            uncached_texts.append(chunk.text)

    if uncached_texts:
        new_embeddings = _embed_texts(uncached_texts)
        for idx_in_uncached, orig_idx in enumerate(uncached_indices):
            chunk = chunks[orig_idx]
            emb = new_embeddings[idx_in_uncached]
            embeddings[orig_idx] = emb
            key = _get_chunk_key(chunk)
            cached_chunks[key] = {
                "filename": chunk.filename,
                "title": chunk.title,
                "embedding": emb,
            }
        cache["chunks"] = cached_chunks
        _save_embeddings_cache(cache)

    return embeddings  # type: ignore[return-value]


def _load_all_docs() -> list[DocChunk]:
    chunks = []
    if not os.path.exists(DOCS_DIR):
        logger.warning(f"Docs directory '{DOCS_DIR}' does not exist.")
        return chunks
    try:
        for fname in sorted(os.listdir(DOCS_DIR)):
            if not fname.endswith(".txt"):
                continue
            path = os.path.join(DOCS_DIR, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            title_line = next((l for l in text.splitlines() if l.startswith("TITLE:")), fname)
            title = title_line.replace("TITLE:", "").strip()
            # Simple paragraph-level chunking
            for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
                chunks.append(DocChunk(filename=fname, title=title, text=para))
    except Exception as e:
        logger.error(f"Error loading documents from '{DOCS_DIR}': {e}", exc_info=True)
    return chunks


def _read_meta(fname: str) -> dict:
    path = os.path.join(DOCS_DIR, fname)
    meta = {"filename": fname}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("TITLE:"):
                    meta["title"] = line.replace("TITLE:", "").strip()
                elif line.startswith("LAST_UPDATED:"):
                    meta["last_updated"] = line.replace("LAST_UPDATED:", "").strip()
                elif line.startswith("OWNER:"):
                    meta["owner"] = line.replace("OWNER:", "").strip()
                elif line.startswith("DOC_TYPE:"):
                    meta["doc_type"] = line.replace("DOC_TYPE:", "").strip()
    except Exception as e:
        logger.warning(f"Error reading metadata for '{fname}': {e}")
    return meta


# ---------------------------------------------------------------------------
# Tool 1: Document retrieval (RAG-lite via Gemini Embeddings)
# ---------------------------------------------------------------------------

@function_tool
def search_documents(query: str, top_k: int = 3) -> str:
    """Search internal SOPs, policies, and project docs for passages relevant
    to the query. Returns the top matching passages with their source filename.

    Args:
        query: The natural-language question or topic to search for.
        top_k: Number of top-matching passages to return (default 3).
    """
    try:
        chunks = _load_all_docs()
        if not chunks:
            return "No documents found in the knowledge base."

        doc_embeddings = _get_doc_embeddings(chunks)
        query_embedding = _embed_texts([query])[0]

        scores = cosine_similarity([query_embedding], doc_embeddings).flatten()

        ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        top = [(s, c) for s, c in ranked[:top_k] if s > 0]

        if not top:
            return "No relevant passages found for that query."

        results = []
        for score, chunk in top:
            results.append(
                f"[source: {chunk.filename} | \"{chunk.title}\" | relevance: {score:.2f}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(results)
    except Exception as e:
        logger.error(f"Failed tool call search_documents: {e}", exc_info=True)
        return f"Error executing document search: {e}"


# ---------------------------------------------------------------------------
# Tool 2: Full document fetch
# ---------------------------------------------------------------------------

@function_tool
def read_document(filename: str) -> str:
    """Read the full text of a specific document by filename, when a passage
    from search_documents needs more context.

    Args:
        filename: Exact filename as returned by search_documents (e.g.
            'policy_access_control.txt').
    """
    try:
        path = os.path.join(DOCS_DIR, filename)
        if not os.path.exists(path):
            available = ", ".join(sorted(os.listdir(DOCS_DIR)))
            return f"File '{filename}' not found. Available files: {available}"
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Failed tool call read_document for '{filename}': {e}", exc_info=True)
        return f"Error reading document '{filename}': {e}"


# ---------------------------------------------------------------------------
# Tool 3: Meeting notes search
# ---------------------------------------------------------------------------

@function_tool
def search_meeting_notes(query: str) -> str:
    """Search past meeting notes for decisions, action items, or discussion
    matching the query. Useful for 'what did we decide about X' questions.

    Args:
        query: Keyword(s) or topic to search for in meeting notes.
    """
    try:
        if not os.path.exists(MEETINGS_PATH):
            logger.error(f"Meeting notes file missing at '{MEETINGS_PATH}'")
            return "Error: Meeting notes database not found."

        with open(MEETINGS_PATH, "r", encoding="utf-8") as f:
            meetings = json.load(f)

        query_terms = query.lower().split()
        matches = []
        for m in meetings:
            haystack = " ".join(
                [m["title"], m["summary"], " ".join(m["decisions"]), " ".join(m["action_items"])]
            ).lower()
            if any(term in haystack for term in query_terms):
                matches.append(m)

        if not matches:
            return "No meeting notes matched that query."

        out = []
        for m in matches:
            out.append(
                f"[{m['id']} | {m['date']} | {m['title']}]\n"
                f"Summary: {m['summary']}\n"
                f"Decisions: {'; '.join(m['decisions']) or 'None recorded'}\n"
                f"Action items: {'; '.join(m['action_items']) or 'None'}"
            )
        return "\n\n---\n\n".join(out)
    except json.JSONDecodeError as e:
        logger.error(f"Malformed JSON in meeting_notes.json at '{MEETINGS_PATH}': {e}", exc_info=True)
        return "Error: Meeting notes database contains malformed JSON."
    except Exception as e:
        logger.error(f"Failed tool call search_meeting_notes: {e}", exc_info=True)
        return f"Error searching meeting notes: {e}"


# ---------------------------------------------------------------------------
# Tool 4: Freshness check (read-only, no approval needed)
# ---------------------------------------------------------------------------

@function_tool
def check_document_freshness() -> str:
    """Scan all documents in the knowledge base and report which ones are
    stale (not updated in over 180 days) and may need review."""
    try:
        today = datetime.date.today()
        report = []
        if not os.path.exists(DOCS_DIR):
            return "No documents directory found."
        for fname in sorted(os.listdir(DOCS_DIR)):
            if not fname.endswith(".txt"):
                continue
            meta = _read_meta(fname)
            last_updated = meta.get("last_updated")
            if not last_updated:
                continue
            try:
                age_days = (today - datetime.date.fromisoformat(last_updated)).days
                status = "STALE" if age_days > STALENESS_THRESHOLD_DAYS else "current"
                report.append(
                    f"{fname} | \"{meta.get('title')}\" | last updated {last_updated} "
                    f"({age_days} days ago) | {status}"
                )
            except ValueError as ve:
                logger.warning(f"Invalid date format in '{fname}': {last_updated} ({ve})")
        return "\n".join(report) if report else "No document metadata found."
    except Exception as e:
        logger.error(f"Failed tool call check_document_freshness: {e}", exc_info=True)
        return f"Error checking document freshness: {e}"


# ---------------------------------------------------------------------------
# Tool 5: Flag a document for review -- requires HUMAN APPROVAL
# ---------------------------------------------------------------------------

async def _needs_human_approval(ctx, input_data, call_id) -> bool:
    # Every call to flag_document_for_review pauses for human approval.
    # This satisfies the assignment's "Human approval (where applicable)" requirement.
    return True


@function_tool(needs_approval=_needs_human_approval)
def flag_document_for_review(filename: str, reason: str) -> str:
    """Formally flag a document as needing review/update in the curator log.
    This is a WRITE action and requires human approval before it executes.

    Args:
        filename: The document filename to flag.
        reason: Why this document needs review (e.g. 'stale, 200+ days old').
    """
    try:
        os.makedirs(os.path.dirname(CURATOR_LOG_PATH), exist_ok=True)
        log = []
        if os.path.exists(CURATOR_LOG_PATH):
            try:
                with open(CURATOR_LOG_PATH, "r", encoding="utf-8") as f:
                    log = json.load(f)
            except json.JSONDecodeError as e:
                logger.error(f"Malformed JSON in curator log '{CURATOR_LOG_PATH}': {e}. Re-initializing log.", exc_info=True)
                log = []

        entry = {
            "filename": filename,
            "reason": reason,
            "flagged_on": datetime.date.today().isoformat(),
        }
        log.append(entry)

        with open(CURATOR_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

        return f"Flagged '{filename}' for review. Reason: {reason}"
    except Exception as e:
        logger.error(f"Failed tool call flag_document_for_review for '{filename}': {e}", exc_info=True)
        return f"Error flagging document '{filename}' for review: {e}"
