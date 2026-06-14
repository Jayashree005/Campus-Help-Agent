from typing import TypedDict, Annotated, List, Optional
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    Central state object passed between all LangGraph nodes.

    Fields:
        messages         : Full conversation history (auto-appended via operator.add)
        query            : The current student query string
        retrieved_docs   : List of document chunks returned by document_retriever
        needs_approval   : Flag set to True when the query is sensitive / low-confidence
        approved         : Set to True by the human approval node after review
        approval_reason  : Human-readable reason why approval was triggered
        final_response   : The finished answer ready to send to the student
        confidence_score : Float 0-1 representing the LLM's self-assessed confidence
        session_id       : Unique ID for this student session (used by MemorySaver)
    """
    messages: Annotated[List[BaseMessage], operator.add]
    query: str
    retrieved_docs: List[dict]
    needs_approval: bool
    approved: Optional[bool]
    approval_reason: Optional[str]
    final_response: Optional[str]
    confidence_score: Optional[float]
    session_id: str
