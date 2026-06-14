# Campus-Help Agent 🎓

An AI-powered intelligent agent designed to assist students with campus-related queries. Powered by **LangGraph** and **Groq (Llama 3.1)**, this agent provides conversational support on various academic and administrative topics.

## 🎯 Topics Covered
- Exams 📝
- Fees & Finance 💰
- Hostel & Accommodation 🛏️
- Attendance 📅
- Placements & Career 💼
- Scholarships 🎓
- Campus Events 🎉

## ✨ Features
- **Conversational Interface**: Interactive Command-Line Interface (CLI) to chat with the agent seamlessly.
- **Stateful Memory**: Maintains the context of the conversation using thread isolation per student session.
- **Human-in-the-Loop (HITL)**: Built-in capabilities to pause execution and request human approval for complex or sensitive queries.
- **Robust Orchestration**: Built on top of LangChain and LangGraph for defining complex stateful logic flows, backed by the intelligence of Groq and Llama 3.1.

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed on your system. 

### Installation

1. **Navigate to the project directory**:
   ```bash
   cd campus_help_agent
   ```

2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Configuration

1. **Set up Environment Variables**:
   Copy the example environment file:
   ```bash
   copy .env.example .env
   ```
   *(On Windows)*
   
   Open the `.env` file and set your API keys, primarily the `GROQ_API_KEY`.

### Running the Agent

Start the agent by running the main entry script:

```bash
python main.py
```

You will enter an interactive session where you can ask your campus-related questions. Type `exit`, `quit`, or `bye` to leave the chat.

## 📁 Project Structure

- `main.py`: The main entry point containing the interactive CLI loop.
- `agent/`: Contains the LangGraph configuration and operational logic (`graph.py`, `nodes.py`).
- `memory/`: Handles session state management and thread configuration (`memory_manager.py`).
- `data/`: Document sources, mock data, or vector stores for the agent to retrieve information.
- `requirements.txt`: Python package dependencies.

---
*Built with ❤️ using LangGraph & Groq.*
# Campus-Help-Agent
