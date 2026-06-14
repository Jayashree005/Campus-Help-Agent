"""
document_retriever Tool
========================
Searches the college_docs.json database for chunks relevant to
the student's query using keyword + scoring-based retrieval.

In a production system, replace the keyword search with a proper
vector store (e.g. ChromaDB / FAISS + Gemini embeddings).
"""

import json
import os
import re
from langchain_core.tools import tool


# ── Load the document database once at import time ──────────────────────────
_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "college_docs.json")

def _load_docs() -> list[dict]:
    with open(_DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["documents"]

_DOCUMENTS = _load_docs()


# ── Keyword relevance scorer ─────────────────────────────────────────────────
def _score(doc: dict, query: str) -> int:
    """
    Returns a relevance score for a document against the query.
    Scoring rules:
      +3  for each query word found in the document title (case-insensitive)
      +1  for each query word found in the document content
      +2  bonus if the document category matches a keyword in the query
    """
    query_words = set(re.findall(r"\w+", query.lower()))
    title_words  = set(re.findall(r"\w+", doc["title"].lower()))
    content_text = doc["content"].lower()
    cat_text     = doc["category"].lower()

    score = 0
    for word in query_words:
        if word in title_words:
            score += 3
        if word in content_text:
            score += 1
        if word in cat_text:
            score += 2
    return score


# ── LangChain tool definition ────────────────────────────────────────────────
@tool
def document_retriever(query: str) -> str:
    """
    Searches the university document database and returns the top-3 most
    relevant document chunks for the given student query.

    Args:
        query: The student's question or topic to search for.

    Returns:
        A formatted string containing matched document excerpts with
        their titles, categories, and source IDs for citation.
    """
    scored = [(doc, _score(doc, query)) for doc in _DOCUMENTS]
    # Filter out completely irrelevant docs, sort by score descending
    relevant = sorted(
        [(doc, sc) for doc, sc in scored if sc > 0],
        key=lambda x: x[1],
        reverse=True
    )[:3]  # Top-3 results

    if not relevant:
        return "No relevant documents found in the university database for this query."

    output_parts = []
    for doc, score in relevant:
        output_parts.append(
            f"[SOURCE: {doc['id']} | {doc['category']} | Score: {score}]\n"
            f"Title  : {doc['title']}\n"
            f"Content: {doc['content']}\n"
        )

    return "\n---\n".join(output_parts)
