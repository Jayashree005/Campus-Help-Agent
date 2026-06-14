"""
nodes.py
=========
Campus-Help Agent nodes — powered by Groq + Llama 3.1 (fast, free, no quota issues).

Architecture:
  - document_retriever called DIRECTLY (pure Python, zero API dependency).
  - Groq LLM used ONLY for synthesis (answer generation).
  - Template fallback if no API key is set.
"""

import os
import re
import time
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from agent.state import AgentState
from agent.tools import document_retriever

load_dotenv()

# ---------------------------------------------------------------------------
# LLM — Groq (lazy singleton)
# ---------------------------------------------------------------------------
_llm = None

def _get_llm():
    """Returns Groq LLM. Returns None if GROQ_API_KEY is not set."""
    global _llm
    if _llm is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return None
        _llm = ChatGroq(
            model="llama-3.1-8b-instant",   # Fast, free, 6000 req/min
            groq_api_key=api_key,
            temperature=0.2,
            max_tokens=1024,
        )
    return _llm


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
_SYNTHESIS_PROMPT = """You are a Campus-Help Agent for a university.
Using ONLY the retrieved university documents below, write a clear and helpful
answer to the student's question.

Rules:
- Cite sources like [SOURCE: doc_id]
- Be concise and student-friendly
- If the docs don't contain the answer, say so honestly
- End your response with: CONFIDENCE: <0.0 to 1.0>
"""

_SENSITIVE_KEYWORDS = [
    "scholarship", "disciplinary", "expel", "suspension", "legal",
    "financial aid", "fee waiver", "appeal", "grievance", "complaint",
    "policy interpretation", "exception", "special permission",
    "medical certificate", "disability", "mental health crisis",
]


# ---------------------------------------------------------------------------
# Template formatter — instant response with no LLM needed
# ---------------------------------------------------------------------------
def _format_response_from_docs(query: str, docs_text: str) -> str:
    """
    Formats retrieved docs into a clean student-facing response.
    Used when no API key is configured.
    """
    if not docs_text or "No relevant documents" in docs_text:
        return (
            f"I searched the university documents for your query but could not "
            "find specific information. Please contact the admin office or check "
            "the student portal for more details."
        )

    sections = [s.strip() for s in docs_text.split("---") if s.strip()]
    lines = ["Here is what I found in the university documents:\n"]

    for i, section in enumerate(sections, 1):
        source_match   = re.search(r"\[SOURCE:\s*([\w]+)\s*\|[^\]]*\]", section)
        title_match    = re.search(r"Title\s*:\s*(.+)", section)
        content_match  = re.search(r"Content:\s*(.+)", section, re.DOTALL)

        source  = source_match.group(1).strip()  if source_match  else f"doc_{i}"
        title   = title_match.group(1).strip()   if title_match   else "University Document"
        content = content_match.group(1).strip() if content_match else section

        if len(content) > 400:
            content = content[:400].rsplit(".", 1)[0] + "."

        lines.append(f"[{i}] {title}  [SOURCE: {source}]")
        lines.append(content)
        lines.append("")

    lines.append("CONFIDENCE: 0.85")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM synthesis with retry + template fallback
# ---------------------------------------------------------------------------
def _synthesise(query: str, docs_text: str) -> str:
    """
    Calls Groq LLM to synthesise a grounded answer from retrieved docs.
    Falls back to template formatter if LLM is unavailable.
    """
    llm = _get_llm()
    if llm is None:
        print("[INFO] GROQ_API_KEY not found — using template formatter.")
        return _format_response_from_docs(query, docs_text)

    messages = [
        SystemMessage(content=_SYNTHESIS_PROMPT),
        HumanMessage(content=(
            f"Student question: {query}\n\n"
            f"Retrieved documents:\n{docs_text}"
        )),
    ]

    for attempt in range(3):
        try:
            response = llm.invoke(messages)
            content  = str(response.content).strip()
            if content:
                return content
            print(f"[Synthesis] Empty response (attempt {attempt+1}/3)")
        except Exception as e:
            err = str(e)
            if "429" in err or "rate" in err.lower() or "quota" in err.lower():
                wait = 2 ** attempt
                print(f"[Synthesis] Rate limit. Retrying in {wait}s... ({attempt+1}/3)")
                time.sleep(wait)
            else:
                print(f"[Synthesis] Error: {e}")
                break

    print("[Synthesis] Using template formatter (LLM unavailable).")
    return _format_response_from_docs(query, docs_text)


# ===========================================================================
# NODE 1 — Agent Node
# ===========================================================================
def agent_node(state: AgentState) -> dict:
    """
    1. Extract query from state
    2. Call document_retriever directly (pure Python — zero API calls)
    3. Synthesise answer via Groq LLM (template fallback if unavailable)
    """
    # Extract student query
    query = state.get("query", "")
    if not query:
        for m in state.get("messages", []):
            if isinstance(m, HumanMessage):
                query = m.content
                break

    print(f"[Retriever] Searching: '{query[:70]}'...")

    # Step 1 — Retrieve (local, instant, no API)
    try:
        docs_text = document_retriever.invoke({"query": query})
    except Exception as e:
        docs_text = ""
        print(f"[Retriever] Error: {e}")

    print("[Synthesis] Generating answer with Groq...")

    # Step 2 — Synthesise
    answer = _synthesise(query, docs_text)

    return {"messages": [AIMessage(content=answer)]}


# ===========================================================================
# NODE 2 — Sensitivity Check
# ===========================================================================
def sensitivity_check_node(state: AgentState) -> dict:
    query = state.get("query", "").lower()
    last  = state["messages"][-1]

    raw = getattr(last, "content", "") or ""
    if isinstance(raw, list):
        raw = " ".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in raw
        )
    text = str(raw)

    confidence = 0.85
    m = re.search(r"CONFIDENCE:\s*([0-9.]+)", text)
    if m:
        try:
            confidence = float(m.group(1))
        except ValueError:
            pass

    is_sensitive = any(kw in query for kw in _SENSITIVE_KEYWORDS)
    is_low_conf  = confidence < 0.75
    needs        = is_sensitive or is_low_conf

    return {
        "needs_approval":   needs,
        "confidence_score": confidence,
        "approval_reason": (
            "Sensitive topic — requires expert review." if is_sensitive
            else f"Low confidence ({confidence:.2f})." if is_low_conf
            else None
        ),
    }


# ===========================================================================
# NODE 3 — Human Approval (HITL)
# ===========================================================================
def human_approval_node(state: AgentState) -> dict:
    print("\n" + "=" * 60)
    print("HUMAN APPROVAL REQUIRED")
    print("=" * 60)
    print(f"Reason : {state.get('approval_reason', 'Sensitive query')}")
    print(f"Query  : {state.get('query', '')}")
    last = state["messages"][-1]
    print("\nPending Response:\n" + "-" * 40)
    print(str(getattr(last, "content", ""))[:500])
    print("-" * 40)

    decision = input("\nApprove? (yes / no / edit): ").strip().lower()
    if decision == "yes":
        return {"approved": True}
    elif decision == "edit":
        edited = input("Enter corrected response:\n> ").strip()
        return {"approved": True, "messages": [AIMessage(content=edited)]}
    else:
        return {"approved": False, "messages": [AIMessage(
            content=(
                "I cannot provide guidance on this topic right now. "
                "Please contact admin@university.edu or visit Room 101, Admin Block."
            )
        )]}


# ===========================================================================
# NODE 4 — Response Node
# ===========================================================================
def response_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    raw  = getattr(last, "content", "") or ""
    if isinstance(raw, list):
        raw = " ".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in raw
        )
    clean = re.sub(r"\s*CONFIDENCE:\s*[0-9.]+", "", str(raw)).strip()
    return {"final_response": clean}


# ===========================================================================
# CONDITIONAL ROUTERS
# ===========================================================================
def route_after_agent(state: AgentState) -> str:
    return "sensitivity_check"

def route_after_sensitivity(state: AgentState) -> str:
    return "human_approval" if state.get("needs_approval") else "response"

def route_after_approval(state: AgentState) -> str:
    return "response"
