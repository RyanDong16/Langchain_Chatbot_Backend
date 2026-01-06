# api.py
import os
import time
from uuid import uuid4
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------

# comment out to prevent crash on Render
# load_dotenv()
# if not os.environ.get("GOOGLE_API_KEY"):
#    raise RuntimeError("GOOGLE_API_KEY missing")

# Load .env locally only (Render uses dashboard env vars)
if os.getenv("RENDER") is None:
    load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY missing")

# --------------------------------------------------
# Simple server-side rate limiting
# --------------------------------------------------
LAST_REQUEST_TIME = 0
MIN_SECONDS_BETWEEN_REQUESTS = 2

# --------------------------------------------------
# LangGraph State
# --------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]

# --------------------------------------------------
# Initialize Gemini model
# --------------------------------------------------
llm = init_chat_model("google_genai:gemini-2.0-flash")

# --------------------------------------------------
# Gemini invoke with retry
# --------------------------------------------------
def invoke_with_retry(messages, retries=1, wait_seconds=20):
    for attempt in range(retries + 1):
        try:
            return llm.invoke(messages)
        except ChatGoogleGenerativeAIError as e:
            if "RESOURCE_EXHAUSTED" in str(e) and attempt < retries:
                time.sleep(wait_seconds)
            else:
                raise

# --------------------------------------------------
# Chatbot node
# --------------------------------------------------
def chatbot(state: State):
    response = invoke_with_retry(state["messages"])
    return {"messages": [response]}

# --------------------------------------------------
# Build LangGraph
# --------------------------------------------------
graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    #allow_origins=["http://localhost:5173"], #comment out for render fix
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Request / Response models
# --------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

# --------------------------------------------------
# In-memory session store
# --------------------------------------------------
sessions: dict[str, State] = {}

# --------------------------------------------------
# Health check
# --------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}

# --------------------------------------------------
# Chat endpoint
# --------------------------------------------------
@app.post("/chat")
def chat(req: ChatRequest):
    global LAST_REQUEST_TIME

    now = time.time()
    if now - LAST_REQUEST_TIME < MIN_SECONDS_BETWEEN_REQUESTS:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    LAST_REQUEST_TIME = now

    session_id = req.session_id or str(uuid4())

    if session_id not in sessions:
        sessions[session_id] = {"messages": []}

    state = sessions[session_id]

    # Add user message
    state["messages"].append(
        {"role": "user", "content": req.message}
    )

    assistant_message = None
    for event in graph.stream(state):
        for value in event.values():
            assistant_message = value["messages"][-1]

    state["messages"].append(assistant_message)

    return {
        "response": assistant_message.content,
        "session_id": session_id,
    }
