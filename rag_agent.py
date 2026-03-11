# rag_agent.py
from __future__ import annotations
from dotenv import load_dotenv
load_dotenv(override=True)

import asyncio
import getpass
import logging
import os
import time
from dataclasses import dataclass
from functools import wraps
from typing import Annotated, Any, Dict, List, Literal, Optional
import aiosqlite
import operator
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.messages import RemoveMessage
from langchain.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing_extensions import NotRequired

from prompts import (
    GENERATOR_SYSTEM_PROMPT,
    QUERY_ANALYZER_PROMPT,
    REVIEWER_SYSTEM_PROMPT,
    REWRITE_PROMPT,
)

# ------------------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------------------

LOGGER_NAME = "rag_agent"


class DefaultFieldsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "node"):
            record.node = "-"
        if not hasattr(record, "duration_ms"):
            record.duration_ms = "-"
        if not hasattr(record, "k"):
            record.k = "-"
        if not hasattr(record, "returned"):
            record.returned = "-"
        return True

def setup_logging(level="INFO") -> logging.Logger:
    logger = logging.getLogger("rag_agent")
    if logger.handlers:
        return logger

    logger.setLevel(level if isinstance(level, int) else level.upper())
    handler = logging.StreamHandler()

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s node=%(node)s duration_ms=%(duration_ms)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)
    handler.addFilter(DefaultFieldsFilter())

    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = setup_logging(os.getenv("LOG_LEVEL", "INFO"))


def timeit(node_name: str):
    def decorator(fn):
        if asyncio.iscoroutinefunction(fn):
            @wraps(fn)
            async def awrapped(*args, **kwargs):
                t0 = time.perf_counter()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    dt_ms = (time.perf_counter() - t0) * 1000
                    logger.info("node_timing node=%s duration_ms=%.2f", node_name, dt_ms)
            return awrapped

        @wraps(fn)
        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000
                logger.info("node_timing node=%s duration_ms=%.2f", node_name, dt_ms)
        return wrapped
    return decorator


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------

MAX_TOKENS_LIMIT = int(os.getenv("MAX_TOKENS_LIMIT", "128000"))  # approx, not exact tokens
CLARIFICATION_COUNTER_LIMIT = int(os.getenv("CLARIFICATION_COUNTER_LIMIT", "3"))
QUERY_REWRITER_LIMIT = int(os.getenv("QUERY_REWRITER_LIMIT", "2"))
QUERY_ANALYZER_CONFIDENCE_THRESHOLD = float(os.getenv("QUERY_ANALYZER_CONFIDENCE_THRESHOLD", "0.75"))

DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "whitepapers_multimodal_new")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_langchain_db")

MODEL_NAME = os.getenv("LLM_MODEL", "google_genai:gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")

CHECKPOINT_DB = os.getenv("RAG_AGENT_DB", "rag_agent.db")


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

def ensure_google_key() -> None:
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")


def approx_token_count(text: str) -> float:
    # your original heuristic: ~4 chars/token
    return len(text) / 4.0


def format_chat_history(messages: List[AnyMessage]) -> str:
    """
    Human-readable transcript like:
    User: ...
    Assistant: ...
    Tool[tool_name]: ...
    """
    lines: List[str] = []
    for msg in messages:
        content = getattr(msg, "content", None)
        if not content:
            continue

        if isinstance(msg, HumanMessage):
            lines.append(f"User: {content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {content}")
        elif isinstance(msg, SystemMessage):
            lines.append(f"System: {content}")
        elif isinstance(msg, ToolMessage):
            # tool_name is not always present; tool_call_id is always present
            tool_name = msg.additional_kwargs.get("tool_name", "tool")
            lines.append(f"Tool[{tool_name}]: {content}")
        else:
            role = getattr(msg, "role", "unknown")
            lines.append(f"{str(role).capitalize()}: {content}")

    return "\n".join(lines)


# ------------------------------------------------------------------------------
# LLM + Vector store + Tooling
# ------------------------------------------------------------------------------

ensure_google_key()

model = init_chat_model(MODEL_NAME, temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

vector_store = Chroma(
    collection_name=CHROMA_COLLECTION,
    embedding_function=embeddings,
    persist_directory=CHROMA_PERSIST_DIR,
)


@tool
def rag_context_retriever(query: str, k: int = DEFAULT_TOP_K) -> str:
    """Retrieve relevant documents from the vector store based on the query."""
    t0 = time.perf_counter()
    docs: List[Document] = vector_store.similarity_search(query, k=k)
    contexts = [d.page_content for d in docs if d and d.page_content]
    formatted = "\n---\n".join(contexts)

    dt_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "retrieval",
        extra={
            "k": k,
            "returned": len(contexts),
            "duration_ms": round(dt_ms, 2),
        },
    )
    return formatted


tools = [rag_context_retriever]
tools_by_name = {t.name: t for t in tools}
model_with_tools = model.bind_tools(tools)


# ------------------------------------------------------------------------------
# State + Structured Outputs
# ------------------------------------------------------------------------------

class AgentState(MessagesState):
    # summaries
    summary_messages: NotRequired[str]
    summary_rag_messages: NotRequired[str]

    # query
    user_query: str
    rewritten_query: NotRequired[str]

    # rag conversation
    rag_messages: Annotated[List[AnyMessage], add_messages]

    # retrieval
    retrieved_contexts: NotRequired[Annotated[List[str], operator.add]]

    # clarification / analysis
    clarification_counter: NotRequired[int]
    query_analyzer_reasoning: NotRequired[str]
    query_analyzer_intent: NotRequired[str]
    query_analyzer_confidence: NotRequired[float]
    query_analyzer_need_clarification: NotRequired[bool]

    # answer + review
    final_response: NotRequired[str]
    is_good_answer: NotRequired[str]
    reviewer_reason: NotRequired[str]
    query_rewriter_counter: NotRequired[int]


class QueryAnalysis(BaseModel):
    rewritten_query: Optional[str] = Field(
        default=None,
        description="A clarified, normalized version of the user query.",
    )
    needs_clarification: bool = Field(
        ...,
        description="Whether the system must ask a clarification question before proceeding.",
    )
    clarification_questions: Optional[List[str]] = Field(
        default=None,
        description="Clarification questions to ask if needs_clarification is True.",
    )
    rationale: Optional[str] = Field(default=None)
    intent: Literal["information_retrieval", "greetings_or_generic"] = Field(
        default="greetings_or_generic"
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AnswerAnalysis(BaseModel):
    is_good_answer: str = Field(..., description="yes or no")
    reviewer_reason: str = Field(...)


model_with_query_analysis = model.with_structured_output(QueryAnalysis)
model_with_answer_evaluation = model.with_structured_output(AnswerAnalysis)


# ------------------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------------------

@timeit("summarize_conversation")
def summarize_conversation(state: AgentState) -> Dict[str, Any]:
    messages: List[AnyMessage] = list(state.get("messages", []))
    summary = state.get("summary_messages", "")

    chat_history = format_chat_history(messages)
    tokens = approx_token_count(chat_history)

    logger.debug("summarize_check", extra={"scope": "messages", "approx_tokens": round(tokens, 2)})

    if tokens < MAX_TOKENS_LIMIT:
        return {}

    logger.info("summarizing", extra={"scope": "messages", "approx_tokens": round(tokens, 2)})

    if summary:
        prompt = (
            f"This is a summary of the conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
    else:
        prompt = "Create a summary of the conversation above:"

    response = model.invoke(messages + [HumanMessage(content=prompt)])

    delete_messages = [RemoveMessage(id=m.id) for m in messages[:-2]]
    return {"summary_messages": response.content, "messages": delete_messages}


@timeit("summarize_rag_conversation")
def summarize_rag_conversation(state: AgentState) -> Dict[str, Any]:
    rag_messages: List[AnyMessage] = list(state.get("rag_messages", []))
    summary = state.get("summary_rag_messages", "")

    chat_history = format_chat_history(rag_messages)
    tokens = approx_token_count(chat_history)

    logger.debug("summarize_check", extra={"scope": "rag_messages", "approx_tokens": round(tokens, 2)})

    if tokens < MAX_TOKENS_LIMIT:
        return {}

    logger.info("summarizing", extra={"scope": "rag_messages", "approx_tokens": round(tokens, 2)})

    if summary:
        prompt = (
            f"This is a summary of the RAG conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
    else:
        prompt = "Create a summary of the RAG conversation above:"

    response = model.invoke(rag_messages + [HumanMessage(content=prompt)])

    delete_messages = [RemoveMessage(id=m.id) for m in rag_messages[:-2]]
    return {"summary_rag_messages": response.content, "rag_messages": delete_messages}


@timeit("query_analyzer_node")
def query_analyzer_node(state: AgentState) -> Command[AgentState]:
    user_query = state["user_query"]

    messages: List[AnyMessage] = list(state.get("messages", []))
    summary_messages = state.get("summary_messages", "")

    # Build chat history WITHOUT mutating state list in place
    chat_history = format_chat_history(messages)
    if summary_messages:
        chat_history = summary_messages + "\n\n" + chat_history

    analysis: QueryAnalysis = model_with_query_analysis.invoke(
        QUERY_ANALYZER_PROMPT.format(chat_history=chat_history, user_query=user_query)
    )

    confidence = float(analysis.confidence or 0.0)
    clarification_counter = int(state.get("clarification_counter", 0) or 0)

    logger.info(
        "query_analysis",
        extra={
            "intent": analysis.intent,
            "confidence": round(confidence, 3),
            "needs_clarification": bool(analysis.needs_clarification),
            "clarification_counter": clarification_counter,
        },
    )

    # Always ensure these lists exist downstream
    base_update: Dict[str, Any] = {
        "messages": messages + [HumanMessage(content=user_query)],
        "retrieved_contexts": [],  # reset each turn
        "rewritten_query": None,
        "query_analyzer_reasoning": analysis.rationale,
        "query_analyzer_intent": analysis.intent,
        "query_analyzer_confidence": analysis.confidence,
        "query_analyzer_need_clarification": analysis.needs_clarification,
        "clarification_counter": 0,  # default reset unless we ask a question
    }

    # Clarification path
    if (
        analysis.needs_clarification
        and confidence > QUERY_ANALYZER_CONFIDENCE_THRESHOLD
        and analysis.clarification_questions
        and clarification_counter < CLARIFICATION_COUNTER_LIMIT
    ):
        question = " ".join(analysis.clarification_questions).strip()
        logger.info("clarification", extra={"question_len": len(question)})

        updated_messages = base_update["messages"] + [AIMessage(content=question)]
        return Command(
            update={
                **base_update,
                "messages": updated_messages,
                "clarification_counter": clarification_counter + 1,
                "final_response": question,
            },
            goto=END,
        )

    # Continue with query (rewritten if available)
    chosen_query = analysis.rewritten_query.strip() if analysis.rewritten_query else user_query

    # Keep the original conversation message history separate from RAG history
    rag_seed = [HumanMessage(content=chosen_query)]

    # If rewrite differs, add it as a "human" message for traceability
    updated_messages = base_update["messages"]
    if analysis.rewritten_query and analysis.rewritten_query.lower() != user_query.lower():
        updated_messages = updated_messages + [HumanMessage(content=chosen_query)]

    return Command(
        update={
            **base_update,
            "messages": updated_messages,
            "rewritten_query": chosen_query,
            "rag_messages": rag_seed,
        },
        goto="generator_node",
    )


@timeit("generator_node")
def generator_node(state: AgentState) -> Dict[str, Any]:
    query = state.get("rewritten_query") or state["user_query"]
    rag_messages: List[AnyMessage] = list(state.get("rag_messages", []))
    rag_summary = state.get("summary_rag_messages", "")

    # Create chat history excluding a trailing duplicate HumanMessage(query)
    history_msgs = rag_messages
    if history_msgs and isinstance(history_msgs[-1], HumanMessage) and history_msgs[-1].content == query:
        history_msgs = history_msgs[:-1]

    chat_history = format_chat_history(history_msgs)
    if rag_summary:
        chat_history = rag_summary + "\n\n" + chat_history

    if isinstance(rag_messages[-1], HumanMessage) and rag_messages[-1].content == query:
        prompt_messages = [
            SystemMessage(content=GENERATOR_SYSTEM_PROMPT + "\n\nCHAT HISTORY:\n" + chat_history),
            HumanMessage(content=f"QUERY INTENT: {state.get('query_analyzer_intent', 'unknown')}\nQUERY: {query}"),
        ]
    else:
        prompt_messages = [
            SystemMessage(content=GENERATOR_SYSTEM_PROMPT + "\n\nCHAT HISTORY:\n" + rag_summary),
        ] + rag_messages

    response = model_with_tools.invoke(prompt_messages)

    logger.debug(
        "generator_response",
        extra={
            "has_tool_calls": bool(getattr(response, "tool_calls", None)),
            "content_len": len(getattr(response, "content", "") or ""),
        },
    )

    return {"rag_messages": [response], "final_response": getattr(response, "content", "")}


@timeit("retriever_node")
def retriever_node(state: AgentState) -> Dict[str, Any]:
    rag_messages: List[AnyMessage] = list(state.get("rag_messages", []))
    if not rag_messages:
        logger.warning("retriever_no_messages")
        return {}

    last = rag_messages[-1]
    tool_calls = getattr(last, "tool_calls", None) or []

    results: List[ToolMessage] = []
    retrieved_obs: List[str] = []

    for call in tool_calls:
        tool_name = call["name"]
        tool_args = call.get("args", {})
        tool_obj = tools_by_name.get(tool_name)

        if tool_obj is None:
            logger.error("unknown_tool", extra={"tool_name": tool_name})
            continue

        observation = tool_obj.invoke(tool_args)

        if tool_name == "rag_context_retriever":
            retrieved_obs.append(observation)

        results.append(ToolMessage(content=observation, tool_call_id=call["id"]))

    logger.info(
        "tool_execution",
        extra={"tool_calls": len(tool_calls), "retrieved_contexts": len(retrieved_obs)},
    )

    return {"rag_messages": results, "retrieved_contexts": retrieved_obs}


def should_continue(state: AgentState) -> Literal["retriever_node", "answer_analyser_node"]:
    rag_messages: List[AnyMessage] = list(state.get("rag_messages", []))
    if not rag_messages:
        return "answer_analyser_node"

    last = rag_messages[-1]
    if getattr(last, "tool_calls", None):
        return "retriever_node"
    return "answer_analyser_node"


@timeit("answer_analyser_node")
def answer_analyser_node(state: AgentState) -> Command[AgentState]:
    query = state.get("rewritten_query") or state["user_query"]
    query_intent = state.get("query_analyzer_intent", "unknown")
    answer = state.get("final_response", "")

    messages: List[AnyMessage] = list(state.get("messages", []))
    summary = state.get("summary_messages", "")

    history_msgs = messages
    if history_msgs and isinstance(history_msgs[-1], HumanMessage) and history_msgs[-1].content == query:
        history_msgs = history_msgs[:-1]

    chat_history = format_chat_history(history_msgs)
    if summary:
        chat_history = summary + "\n\n" + chat_history

    retrieved_contexts = list(state.get("retrieved_contexts", []) or [])
    formatted_contexts = "\n---\n".join(retrieved_contexts)

    analysis: AnswerAnalysis = model_with_answer_evaluation.invoke(
        REVIEWER_SYSTEM_PROMPT.format(
            chat_history=chat_history,
            query_intent=query_intent,
            user_query=query,
            answer=answer,
            formatted_contexts=formatted_contexts,
        )
    )

    counter = int(state.get("query_rewriter_counter", 0) or 0)

    logger.info(
        "answer_review",
        extra={
            "is_good_answer": analysis.is_good_answer,
            "counter": counter,
            "limit": QUERY_REWRITER_LIMIT,
        },
    )

    if analysis.is_good_answer.strip().lower() == "yes" or counter >= QUERY_REWRITER_LIMIT:
        # append assistant response to main chat messages
        return Command(
            update={
                "is_good_answer": analysis.is_good_answer,
                "reviewer_reason": analysis.reviewer_reason,
                "final_response": answer,
                "messages": [AIMessage(content=answer)],
                "query_rewriter_counter": 0,
            },
            goto=END,
        )

    return Command(
        update={
            "is_good_answer": analysis.is_good_answer,
            "reviewer_reason": analysis.reviewer_reason,
        },
        goto="query_rewriter_node",
    )


@timeit("query_rewriter_node")
def query_rewriter_node(state: AgentState) -> Command[AgentState]:
    counter = int(state.get("query_rewriter_counter", 0) or 0) + 1

    query = state.get("rewritten_query") or state["user_query"]
    query_intent = state.get("query_analyzer_intent", "unknown")
    answer = state.get("final_response", "")
    reviewer_reason = state.get("reviewer_reason", "")

    messages: List[AnyMessage] = list(state.get("messages", []))
    summary = state.get("summary_messages", "")

    history_msgs = messages
    if history_msgs and isinstance(history_msgs[-1], HumanMessage) and history_msgs[-1].content == query:
        history_msgs = history_msgs[:-1]

    chat_history = format_chat_history(history_msgs)
    if summary:
        chat_history = summary + "\n\n" + chat_history

    retrieved_contexts = list(state.get("retrieved_contexts", []) or [])
    formatted_contexts = "\n---\n".join(retrieved_contexts)

    rewritten = model.invoke(
        REWRITE_PROMPT.format(
            user_query=query,
            query_intent=query_intent,
            reviewer_reason=reviewer_reason,
            answer=answer,
            chat_history=chat_history,
            formatted_contexts=formatted_contexts,
        )
    ).content.strip()

    logger.info(
        "query_rewrite",
        extra={"counter": counter, "rewritten_len": len(rewritten)},
    )

    return Command(
        update={"rewritten_query": rewritten, "query_rewriter_counter": counter},
        goto="generator_node",
    )


# ------------------------------------------------------------------------------
# Graph assembly
# ------------------------------------------------------------------------------

async def build_agent(db_path: str = CHECKPOINT_DB):
    """
    Builds + compiles the agent with AsyncSqliteSaver checkpointer.
    """
    conn = await aiosqlite.connect(db_path)
    checkpointer = AsyncSqliteSaver(conn)

    g = StateGraph(AgentState)

    g.add_node("summarize_conversation", summarize_conversation)
    g.add_node("summarize_rag_conversation", summarize_rag_conversation)
    g.add_node("query_analyzer_node", query_analyzer_node)

    g.add_node("generator_node", generator_node)
    g.add_node("retriever_node", retriever_node)
    g.add_node("answer_analyser_node", answer_analyser_node)
    g.add_node("query_rewriter_node", query_rewriter_node)

    # Start: run summarizers (both safe as no-ops when under limit), then analyze query
    g.add_edge(START, "summarize_conversation")
    g.add_edge(START, "summarize_rag_conversation")
    g.add_edge("summarize_conversation", "query_analyzer_node")
    g.add_edge("summarize_rag_conversation", "query_analyzer_node")

    # RAG loop
    g.add_conditional_edges("generator_node", should_continue, ["retriever_node", "answer_analyser_node"])
    g.add_edge("retriever_node", "generator_node")

    compiled = g.compile(checkpointer=checkpointer)
    return compiled


# ------------------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------------------
_agent = None
_agent_lock = asyncio.Lock()

async def get_agent():
    """
    Lazily build + compile the agent once per process.
    Safe under concurrency.
    """
    global _agent
    if _agent is not None:
        return _agent

    async with _agent_lock:
        if _agent is None:
            _agent = await build_agent()
    return _agent


async def user_query_handler(user_query: str, session_id: str) -> str:
    agent = await get_agent()
    config = {"configurable": {"thread_id": session_id}}
    resp = await agent.ainvoke({"user_query": user_query}, config=config)
    return resp.get("final_response", "")


async def get_state(session_id: str) -> Dict[str, Any]:
    agent = await get_agent()
    rstate = await agent.aget_state(config={"configurable": {"thread_id": session_id}})
    return dict(rstate.values)


# -----------------------------------------------------------------------------
# Run with: python app.py
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # IMPORTANT: do NOT use reload here. Reload requires starting uvicorn from CLI.
    uvicorn.run(
        "app:app",  # if you rename file, update this to "main:app"
        host="0.0.0.0",
        port=8000,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )