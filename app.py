import os
import json
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_groq import ChatGroq

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_huggingface import HuggingFaceEmbeddings  # Updated HF Import
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.messages import SystemMessage, HumanMessage  # For robust prompt handling
from dotenv import load_dotenv

# 1. Setup API Keys
load_dotenv() 
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found. Please set it in your .env file.")

app = FastAPI()

# 2. Setup RAG Vector Store (Runs on startup)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
try:
    with open("knowledge.txt", "r") as f:
        text = f.read()
    text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    docs = text_splitter.create_documents([text])
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever()
except FileNotFoundError:
    print("Warning: knowledge.txt not found. Please create it for the RAG pipeline.")
    retriever = None

# 3. Define Tools for the Agent
@tool
def get_user_transactions(category: str = None) -> str:
    """Use this tool to fetch the user's bank transactions. Can optionally filter by category."""
    try:
        with open("transactions.json", "r") as f:
            data = json.load(f)
        if category:
            data = [d for d in data if d["category"].lower() == category.lower()]
        return json.dumps(data)
    except FileNotFoundError:
        return "Error: transactions.json file not found."

@tool
def get_financial_advice(query: str) -> str:
    """Use this tool to answer general questions about budgeting, saving, or financial strategies."""
    if retriever:
        docs = retriever.invoke(query)
        return "\n".join([doc.page_content for doc in docs])
    return "Financial knowledge base is currently unavailable."

tools = [get_user_transactions, get_financial_advice]

# 4. Setup the LangGraph Agent using Groq
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Create agent without the problematic modifier parameter
agent_executor = create_react_agent(llm, tools)

# 5. FastAPI Endpoints
class UserQuery(BaseModel):
    query: str

@app.post("/chat")
async def chat_endpoint(request: UserQuery):
    try:
        # Future-proof way: Inject System and Human messages dynamically at runtime
        inputs = {
            "messages": [
                SystemMessage(content="You are a helpful Personal Finance Assistant. Use tools to fetch data or advice. Do not guess financial data. If the user asks about their spending, always use the get_user_transactions tool. If they ask for advice, use the get_financial_advice tool."),
                HumanMessage(content=request.query)
            ]
        }
        response = agent_executor.invoke(inputs)
        
        # Extract the final answer from the last message in the sequence
        final_answer = response["messages"][-1].content
        return {"reply": final_answer}
    except Exception as e:
        return {"reply": f"An error occurred: {str(e)}"}

@app.get("/api/transactions")
async def mock_api_transactions():
    try:
        with open("transactions.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"error": "transactions.json not found"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)