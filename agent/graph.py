"""
graph.py
=========
Assembles the Campus-Help Agent StateGraph.

Simplified graph — document_retriever is called directly inside agent_node
so no separate tool_node is needed in the graph.

Graph flow:
  START -> agent_node -> sensitivity_check -> response -> END
                                           -> human_approval -> response -> END
"""

from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from agent.nodes import (
    agent_node,
    sensitivity_check_node,
    human_approval_node,
    response_node,
    route_after_agent,
    route_after_sensitivity,
    route_after_approval,
)
from memory.memory_manager import create_memory


def build_graph():
    """
    Builds and compiles the Campus-Help Agent StateGraph.

    Compilation:
        checkpointer     : MemorySaver for multi-turn conversational memory.
        interrupt_before : ["human_approval"] — graph pauses for HITL review.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("agent",             agent_node)
    graph.add_node("sensitivity_check", sensitivity_check_node)
    graph.add_node("human_approval",    human_approval_node)
    graph.add_node("response",          response_node)

    # Edges
    graph.add_edge(START, "agent")

    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"sensitivity_check": "sensitivity_check"},
    )

    graph.add_conditional_edges(
        "sensitivity_check",
        route_after_sensitivity,
        {
            "human_approval": "human_approval",
            "response":       "response",
        },
    )

    graph.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {"response": "response"},
    )

    graph.add_edge("response", END)

    # Compile with memory checkpointer and HITL interrupt
    memory = create_memory()
    compiled = graph.compile(
        checkpointer=memory,
        interrupt_before=["human_approval"],
    )
    return compiled


campus_agent = build_graph()
