# AI-Powered Personal Finance Assistant

An intelligent, agentic conversational AI system designed to help users track spending, analyze financial transactions, and receive actionable financial advice using a unified chat interface.

## 🏗️ System Architecture & Design Decisions

This project implements a modular, scalable architecture using **Separation of Concerns (SoC)**:
1. **The Orchestrator (n8n):** Handles workflow automation, webhook routing, and provides a clean chat UI.
2. **The Brain (FastAPI & LangGraph):** A locally hosted Python backend that powers the AI agent. 
3. **The Agentic Router (LLaMA 3.3 via Groq):** Instead of hardcoded `if/else` statements, the system uses an LLM to dynamically route user intents to the appropriate tools.
4. **The RAG Pipeline:** Utilizes HuggingFace Embeddings and FAISS vector store for fast, accurate financial advice retrieval.

## ✨ Features
* **Multi-Turn Chat Support:** Natural language interactions.
* **Agent-Based Tool Calling:** Automatically decides whether to query the transaction API or search the knowledge base.
* **Mock Transaction API:** A simulated endpoint providing banking data (`transactions.json`).
* **Retrieval-Augmented Generation (RAG):** Context-aware financial advice grounded in provided documents.

## 🛠️ Tech Stack
* **LLM:** Groq API (LLaMA-3.3-70b-versatile) for lightning-fast inference.
* **Agent Framework:** LangGraph & LangChain.
* **Backend:** FastAPI & Pydantic.
* **Vector DB:** FAISS (Facebook AI Similarity Search).
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`).
* **Orchestration:** n8n.

## 🚀 Setup & Installation

**1. Clone the repository:**
\`\`\`bash
git clone <your-repo-url>
cd <repo-name>
\`\`\`

**2. Install dependencies:**
\`\`\`bash
pip install -r requirements.txt
\`\`\`

**3. Set up Environment Variables:**
Create a `.env` file in the root directory and add your Groq API key:
\`\`\`env
GROQ_API_KEY=your_api_key_here
\`\`\`

**4. Run the Backend Server:**
\`\`\`bash
python app.py
\`\`\`
*The API will start at `http://127.0.0.1:8000`*

**5. Import n8n Workflow:**
Import the provided `workflow.json` into your local n8n instance and execute the Chat Trigger to start interacting.

## 💡 Example Queries
* **API Routing:** "How much did I spend on Food?"
* **RAG Routing:** "What is the difference between snowball and avalanche method?"
