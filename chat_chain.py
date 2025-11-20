"""
chat_chain.py

Connects:
- `data/courses.json` for structured course data
- FAISS vectorstore for retrieval
- Groq LLM (via langchain-groq ChatGroq)
- A simple in-memory conversation history

Special behavior:
- For *prerequisite* questions like "What are the prerequisites for CSE 2050?",
  we first do a direct lookup in courses.json and answer deterministically
  from that data (no LLM). This avoids hallucinating prereqs.
- For all other questions we use RAG: retrieve from FAISS and call the LLM.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# Paths & globals
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
COURSES_JSON_PATH = DATA_DIR / "courses.json"
FAISS_DIR = DATA_DIR / "faiss_index"

# Simple session history: {session_id: ["User: ...", "Assistant: ...", ...]}
_SESSION_HISTORY: Dict[str, List[str]] = {}

# Lazily inited singletons
_VECTORSTORE: Optional[FAISS] = None
_LLM: Optional[ChatGroq] = None
_COURSES_BY_CODE: Optional[Dict[str, Dict[str, Any]]] = None

# Limits to keep Groq requests under token caps
MAX_HISTORY_LINES = 12          # keep last 6 turns (user+assistant)
MAX_CONTEXT_CHARS = 6000        # rough cap on retrieved context size


class ChatPipelineError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_courses_json() -> List[Dict[str, Any]]:
    if not COURSES_JSON_PATH.exists():
        raise ChatPipelineError(
            f"{COURSES_JSON_PATH} not found. Run `python ingest.py` first."
        )
    with COURSES_JSON_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ChatPipelineError("courses.json should contain a list of entries.")
    return data


def _get_courses_by_code() -> Dict[str, Dict[str, Any]]:
    global _COURSES_BY_CODE
    if _COURSES_BY_CODE is not None:
        return _COURSES_BY_CODE

    data = _load_courses_json()
    by_code: Dict[str, Dict[str, Any]] = {}

    for entry in data:
        code = entry.get("course_code")
        if not code:
            continue
        norm = str(code).upper().strip()
        by_code[norm] = entry

    _COURSES_BY_CODE = by_code
    return _COURSES_BY_CODE


def _get_vectorstore() -> FAISS:
    global _VECTORSTORE
    if _VECTORSTORE is not None:
        return _VECTORSTORE

    if not FAISS_DIR.exists():
        raise ChatPipelineError(
            f"FAISS index directory not found at {FAISS_DIR}. "
            "Run `python ingest.py` first."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    _VECTORSTORE = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return _VECTORSTORE


def _get_llm() -> ChatGroq:
    global _LLM
    if _LLM is not None:
        return _LLM

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ChatPipelineError(
            "GROQ_API_KEY is not set in the environment. Set it before running the app."
        )

    # You can swap this for a smaller model if you ever want:
    # e.g. "llama-3.1-8b-instant"
    model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    _LLM = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.2,
    )
    return _LLM


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------

def _get_history_text(session_id: str) -> str:
    lines = _SESSION_HISTORY.get(session_id, [])
    # Only keep the most recent couple of turns so the prompt doesn't explode
    if len(lines) > MAX_HISTORY_LINES:
        lines = lines[-MAX_HISTORY_LINES:]
    return "\n".join(lines)


def _append_history(session_id: str, user: str, assistant: str) -> None:
    history = _SESSION_HISTORY.setdefault(session_id, [])
    history.append(f"User: {user}")
    history.append(f"Assistant: {assistant}")


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

def classify_intent(question: str) -> str:
    q = question.lower()

    if "prereq" in q or "prerequisite" in q or "pre-req" in q:
        return "prerequisites"

    if "concentration" in q or "track" in q or "focus area" in q:
        return "concentration_advice"

    if "schedule" in q or "next semester" in q or "what should i take" in q:
        return "schedule_planning"

    if "requirement" in q or "core courses" in q or "bs in computer science" in q:
        return "program_requirements"

    if "cse " in q or "course" in q or "class" in q:
        return "course_details"

    return "general"


# ---------------------------------------------------------------------------
# Prompt template for RAG mode
# ---------------------------------------------------------------------------

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful academic advisor for the University of "
                "Connecticut (UConn) Computer Science & Engineering (CSE) "
                "undergraduate program.\n\n"
                "You can answer questions about:\n"
                "- CSE courses (description, level, relationships)\n"
                "- prerequisites and recommended preparation\n"
                "- CS concentrations\n"
                "- high-level schedule planning ideas\n\n"
                "CRITICAL RULES:\n"
                "- Use ONLY the information in the provided context for factual "
                "  statements about UConn courses and requirements.\n"
                "- If the context does not contain the answer, say "
                "\"I'm not sure based on the catalog data I have\" and suggest "
                "checking the official UConn catalog or contacting an advisor.\n"
                "- Quote course codes like CSE 2050 exactly.\n"
                "- Be concise and student-friendly.\n\n"
                "Conversation history (for context, do not repeat verbatim):\n"
                "{history}\n\n"
                "Interpreted intent for this question: {intent}\n\n"
                "Relevant catalog and concentration context:\n"
                "--------------------\n"
                "{context}\n"
                "--------------------\n"
            ),
        ),
        ("human", "{question}"),
    ]
)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _format_docs(docs: List[Document]) -> str:
    lines: List[str] = []
    for d in docs:
        meta = d.metadata or {}
        code = meta.get("course_code", "N/A")
        title = meta.get("title", "")
        categories = ", ".join(meta.get("categories", [])) or "uncategorized"
        source = meta.get("source", "catalog")

        header = f"[{code}] {title} ({categories}) - source: {source}"
        lines.append(header)
        lines.append(d.page_content.strip())
        lines.append("")
    return "\n".join(lines)


def _extract_sources(docs: List[Document]) -> List[str]:
    seen: Set[str] = set()
    sources: List[str] = []
    for d in docs:
        meta = d.metadata or {}
        code = meta.get("course_code") or meta.get("title") or "Unknown item"
        source = meta.get("source", "catalog")
        label = f"{code} ({source})"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def _extract_course_code_from_question(question: str) -> Optional[str]:
    m = re.search(r"\bCSE\s*\d{4}\b", question.upper())
    if not m:
        return None
    code = m.group(0).upper()
    code = re.sub(r"\s+", " ", code.replace("CSE", "CSE ")).strip()
    return code


def _rerank_for_course(
    docs: List[Document], target_course: Optional[str]
) -> List[Document]:
    if not target_course:
        return docs
    target_course = target_course.upper().strip()
    exact: List[Document] = []
    others: List[Document] = []
    for d in docs:
        meta = d.metadata or {}
        code = (meta.get("course_code") or "").upper().strip()
        if code == target_course:
            exact.append(d)
        else:
            others.append(d)
    return exact + others


# ---------------------------------------------------------------------------
# Deterministic prereq answers from JSON
# ---------------------------------------------------------------------------

def _answer_prereq_from_json(
    user_message: str, session_id: str
) -> Optional[Dict[str, Any]]:
    """
    If the user is asking about prerequisites for a specific CSE course,
    answer directly from courses.json without calling the LLM.

    Returns a response dict or None if we couldn't confidently answer.
    """
    course_code = _extract_course_code_from_question(user_message)
    if not course_code:
        return None

    courses_by_code = _get_courses_by_code()
    entry = courses_by_code.get(course_code.upper())
    if not entry:
        return None

    prereqs = entry.get("prerequisites") or []
    rec = entry.get("recommended_prep") or ""

    if prereqs:
        if len(prereqs) == 1:
            prereq_text = prereqs[0]
            reply = (
                f"According to the UConn catalog, the prerequisite for {course_code} "
                f"is {prereq_text}."
            )
        else:
            if len(prereqs) == 2:
                list_text = f"{prereqs[0]} or {prereqs[1]}"
            else:
                # For 3+ we don't know exact 'and/or' semantics, so say "one of"
                inner = ", ".join(prereqs[:-1]) + f", or {prereqs[-1]}"
                list_text = inner
            reply = (
                f"According to the UConn catalog, you need one of the following "
                f"before taking {course_code}: {list_text}."
            )
    else:
        reply = (
            f"The catalog entry I have for {course_code} doesn't list any formal "
            "prerequisites."
        )

    if rec:
        reply += f" Recommended preparation: {rec}"

    sources = [f"{course_code} ({entry.get('source', 'catalog')})"]

    _append_history(session_id, user_message, reply)
    return {
        "reply": reply,
        "sources": sources,
        "intent": "prerequisites",
    }


# ---------------------------------------------------------------------------
# Main public entrypoint
# ---------------------------------------------------------------------------

def answer_question(
    user_message: str, session_id: Optional[str] = None
) -> Dict[str, Any]:
    if not user_message:
        raise ChatPipelineError("Cannot answer an empty question.")

    if session_id is None:
        session_id = "default"

    intent = classify_intent(user_message)

    # Fast path: prereq lookup directly from JSON
    if intent == "prerequisites":
        direct = _answer_prereq_from_json(user_message, session_id)
        if direct is not None:
            return direct

    # Otherwise, use RAG.
    vectorstore = _get_vectorstore()
    # Use fewer docs to keep context small
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    retrieved_docs: List[Document] = retriever.invoke(user_message)

    if intent == "prerequisites":
        # Even if JSON lookup failed, still try to push the exact course doc
        course_code = _extract_course_code_from_question(user_message)
        retrieved_docs = _rerank_for_course(retrieved_docs, course_code)

    context_text = _format_docs(retrieved_docs)

    # Hard cap the context size so Groq doesn't reject the request
    if len(context_text) > MAX_CONTEXT_CHARS:
        context_text = context_text[:MAX_CONTEXT_CHARS]

    sources = _extract_sources(retrieved_docs)

    history_text = _get_history_text(session_id)
    llm = _get_llm()
    chain = PROMPT | llm

    response_message = chain.invoke(
        {
            "question": user_message,
            "context": context_text,
            "history": history_text,
            "intent": intent,
        }
    )

    reply_text = (
        response_message.content
        if hasattr(response_message, "content")
        else str(response_message)
    )

    _append_history(session_id, user_message, reply_text)

    return {
        "reply": reply_text,
        "sources": sources,
        "intent": intent,
    }
