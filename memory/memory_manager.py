"""
memory_manager.py
=================
Wraps LangGraph's MemorySaver to provide thread-based (per-session)
conversational memory for the Campus-Help Agent.

How LangGraph Memory Works:
----------------------------
LangGraph uses a "checkpointer" pattern. After every node execution,
the full AgentState is serialized and saved to the checkpointer store
keyed by `thread_id` (our session_id). On the next invocation with
the same thread_id, the full state — including all past messages —
is rehydrated automatically. This gives us persistent multi-turn memory
without any manual database code.

MemorySaver stores everything in-memory (RAM). For production, replace
with SqliteSaver or AsyncPostgresSaver for durable persistence.
"""

from langgraph.checkpoint.memory import MemorySaver


def create_memory() -> MemorySaver:
    """
    Creates and returns a MemorySaver instance.

    MemorySaver is an in-process checkpointer that stores the full
    AgentState after every node execution, keyed by thread_id.

    Production alternatives:
        - SqliteSaver    : Persistent across restarts, single-process
        - PostgresSaver  : Distributed, multi-process production systems
    """
    return MemorySaver()


def get_thread_config(session_id: str) -> dict:
    """
    Returns the LangGraph config dict for a given session.
    Pass this config to graph.invoke() / graph.stream() so LangGraph
    loads and saves the correct memory thread.

    Args:
        session_id: Unique string identifying the student's session.

    Returns:
        Config dict with thread_id set for the checkpointer.
    """
    return {"configurable": {"thread_id": session_id}}
