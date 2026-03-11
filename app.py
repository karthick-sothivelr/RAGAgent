from __future__ import annotations

import os
import logging
from typing import Any, Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

import rag_agent

logger = logging.getLogger("rag_api")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
from typing import Any

def normalize_final_response(final_response: Any) -> str:
    """
    Handles common shapes:
    - "text..."
    - [{"text": "..."}]
    - [{"content": "..."}]
    - {"text": "..."} or {"content": "..."}
    - [{"message": {"content": "..."}}], etc (best-effort)
    """
    if final_response is None:
        return ""

    # 1) Already a string
    if isinstance(final_response, str):
        return final_response

    # 2) Dict-like
    if isinstance(final_response, dict):
        # common keys
        for k in ("text", "content", "final_response", "response", "answer"):
            v = final_response.get(k)
            if isinstance(v, str):
                return v
        # best-effort: stringify
        return str(final_response)

    # 3) List-like (often [{"text": "..."}] or messages)
    if isinstance(final_response, list):
        if not final_response:
            return ""

        first = final_response[0]

        # list of strings
        if isinstance(first, str):
            return "\n".join(s for s in final_response if isinstance(s, str))

        # list of dicts
        if isinstance(first, dict):
            for k in ("text", "content", "final_response", "response", "answer"):
                v = first.get(k)
                if isinstance(v, str):
                    return v

            # nested common patterns
            msg = first.get("message")
            if isinstance(msg, dict):
                for k in ("content", "text"):
                    v = msg.get(k)
                    if isinstance(v, str):
                        return v

            # fallback: stringify first
            return str(first)

        # list of message objects (LangChain/LCEL) – best effort
        content = getattr(first, "content", None)
        if isinstance(content, str):
            return content

        return str(first)

    # 4) Any other object – best effort
    content = getattr(final_response, "content", None)
    if isinstance(content, str):
        return content

    return str(final_response)


_agent = None

async def get_agent():
    global _agent
    if _agent is None:
        _agent = await rag_agent.build_agent()
        logger.info("Agent compiled and ready.")
    return _agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await get_agent()   # warm-start (optional)
    yield
    # Shutdown (optional): close resources if you expose them from rag_agent


app = FastAPI(title="RAG Agent API", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    user_query: str = Field(..., min_length=1)

class QueryResponse(BaseModel):
    session_id: str
    response: str

class StateResponse(BaseModel):
    session_id: str
    state: Dict[str, Any]


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest):
    agent = await get_agent()
    try:
        config = {"configurable": {"thread_id": payload.session_id}}
        resp = await agent.ainvoke({"user_query": payload.user_query}, config=config)
        raw = resp.get("final_response", "")
        final_response = normalize_final_response(raw)
        # final_response = resp.get("final_response", "")[0].get("text", "")
        return QueryResponse(session_id=payload.session_id, response=final_response)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state/{session_id}", response_model=StateResponse)
async def state_endpoint(session_id: str):
    agent = await get_agent()
    try:
        rstate = await agent.aget_state(config={"configurable": {"thread_id": session_id}})
        return StateResponse(session_id=session_id, state=dict(rstate.values))
    except Exception as e:
        logger.exception("State fetch failed")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
