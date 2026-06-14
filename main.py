"""
main.py -- Campus-Help Agent Entry Point
========================================
Run:
    python main.py

Environment:
    Requires GOOGLE_API_KEY in a .env file (copy from .env.example).
"""

import sys
import io

# Force UTF-8 output so emojis and box-drawing chars work on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent.graph import campus_agent
from memory.memory_manager import get_thread_config

load_dotenv()

# ── ANSI colour helpers ───────────────────────────────────────────────────────
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

BANNER = f"""
{CYAN}{BOLD}
+======================================================+
|        [CAMPUS-HELP AGENT]                           |
|        Powered by LangGraph + Google Gemini          |
+======================================================|
|  Ask me about: Exams | Fees | Hostel | Attendance    |
|                Placements | Scholarships | Events    |
|  Type 'exit' or 'quit' to leave                      |
+======================================================+{RESET}
"""


def run_agent(query: str, session_id: str) -> str:
    """
    Invokes the LangGraph agent with the student's query.

    Args:
        query      : The student's question string.
        session_id : Unique session ID (maps to a memory thread).

    Returns:
        The agent's final formatted response string.
    """
    config = get_thread_config(session_id)

    initial_state = {
        "messages":       [HumanMessage(content=query)],
        "query":          query,
        "retrieved_docs": [],
        "needs_approval": False,
        "approved":       None,
        "approval_reason":None,
        "final_response": None,
        "confidence_score": None,
        "session_id":     session_id,
    }

    # ── Stream execution step-by-step ────────────────────────────────────
    final_state = None
    print(f"\n{YELLOW}[Thinking...]{RESET}")

    for step in campus_agent.stream(initial_state, config=config, stream_mode="values"):
        final_state = step

    # ── Handle HITL interrupt: graph paused before human_approval ─────────
    snapshot = campus_agent.get_state(config)
    if snapshot.next and "human_approval" in snapshot.next:
        # Graph is paused — run the approval interaction
        print(f"\n{YELLOW}[Approval required. Resuming after review...]{RESET}")
        for step in campus_agent.stream(None, config=config, stream_mode="values"):
            final_state = step

    # ── Extract the final response ────────────────────────────────────────
    if final_state:
        return final_state.get("final_response") or _last_ai_content(final_state)

    return "I'm sorry, I couldn't process your request. Please try again."


def _last_ai_content(state: dict) -> str:
    """Fallback: extract content from the last AIMessage in messages."""
    from langchain_core.messages import AIMessage
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            return msg.content
    return "No response generated."


def main():
    """Main interactive CLI loop."""
    print(BANNER)

    # Each student session gets a unique thread ID for memory isolation
    session_id = str(uuid.uuid4())
    print(f"{CYAN}Session ID: {session_id[:8]}...{RESET}\n")

    while True:
        try:
            user_input = input(f"{BOLD}You:{RESET} ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "bye"):
                print(f"\n{GREEN}Goodbye! Good luck with your studies!{RESET}\n")
                sys.exit(0)

            response = run_agent(user_input, session_id)

            print(f"\n{GREEN}{BOLD}[Campus Agent]:{RESET}")
            print(f"{response}\n")
            print("-" * 60)

        except KeyboardInterrupt:
            print(f"\n\n{GREEN}Session ended. Goodbye!{RESET}\n")
            sys.exit(0)
        except Exception as e:
            print(f"\n{RED}Error: {e}{RESET}\n")


if __name__ == "__main__":
    main()
