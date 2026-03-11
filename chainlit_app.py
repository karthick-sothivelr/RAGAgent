import os
import json
import uuid
from typing import Any, Dict, List

import httpx
import chainlit as cl
from chainlit.input_widget import Switch

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "60"))
CONTEXT_PREVIEW_CHARS = int(os.getenv("CONTEXT_PREVIEW_CHARS", "800"))
MAX_CONTEXT_PREVIEWS = int(os.getenv("MAX_CONTEXT_PREVIEWS", "3"))


def pretty(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def truncate(text: str, n: int) -> str:
    if text is None:
        return ""
    text = str(text)
    return text if len(text) <= n else text[:n] + "…"


async def call_query(session_id: str, user_query: str) -> str:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.post(
            f"{API_BASE_URL}/query",
            json={"session_id": session_id, "user_query": user_query},
        )
        r.raise_for_status()
        data = r.json()
        return data.get("response", "")


async def call_state(session_id: str) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.get(f"{API_BASE_URL}/state/{session_id}")
        r.raise_for_status()
        return r.json().get("state", {})


def summarize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    retrieved_contexts: List[str] = state.get("retrieved_contexts") or []
    messages = state.get("messages") or []
    rag_messages = state.get("rag_messages") or []

    return {
        "query": {
            "user_query": state.get("user_query"),
            "rewritten_query": state.get("rewritten_query"),
            "intent": state.get("query_analyzer_intent"),
            "confidence": state.get("query_analyzer_confidence"),
            "needs_clarification": state.get("query_analyzer_need_clarification"),
            "clarification_counter": state.get("clarification_counter"),
        },
        "review": {
            "is_good_answer": state.get("is_good_answer"),
            "reviewer_reason": state.get("reviewer_reason"),
            "query_rewriter_counter": state.get("query_rewriter_counter"),
        },
        "retrieval": {
            "contexts_count": len(retrieved_contexts),
            "contexts_preview": [
                truncate(c, CONTEXT_PREVIEW_CHARS) for c in retrieved_contexts[:MAX_CONTEXT_PREVIEWS]
            ],
        },
        "memory": {
            "summary_messages_len": len(state.get("summary_messages") or ""),
            "summary_rag_messages_len": len(state.get("summary_rag_messages") or ""),
            "messages_count": len(messages),
            "rag_messages_count": len(rag_messages),
        },
    }


async def send_debug_panel(session_id: str, state: Dict[str, Any], *, title: str = "Debug Panel"):
    s = summarize_state(state)

    md = f"""
### 🧪 {title}

**Session:** `{session_id}`  
**Intent:** `{s["query"]["intent"]}`  | **Confidence:** `{s["query"]["confidence"]}`  
**Needs Clarification:** `{s["query"]["needs_clarification"]}`  | **Clarifications so far:** `{s["query"]["clarification_counter"]}`  
**Query Rewrites so far:** `{s["review"]["query_rewriter_counter"]}`  
**Answer OK?:** `{s["review"]["is_good_answer"]}`  

**Reviewer reason (preview):**
> {truncate(s["review"]["reviewer_reason"] or "", 400)}

**Retrieval:** contexts=`{s["retrieval"]["contexts_count"]}` (showing up to {MAX_CONTEXT_PREVIEWS} previews)
"""

    if s["retrieval"]["contexts_preview"]:
        md += "\n**Context previews:**\n"
        for i, c in enumerate(s["retrieval"]["contexts_preview"], start=1):
            md += (
                f"\n<details>\n"
                f"<summary>Context {i} (preview)</summary>\n\n"
                f"```text\n{c}\n```\n"
                f"</details>\n"
            )

    md += f"""
\n**Memory:** messages={s["memory"]["messages_count"]}, rag_messages={s["memory"]["rag_messages_count"]},
summary_chars={s["memory"]["summary_messages_len"]}, rag_summary_chars={s["memory"]["summary_rag_messages_len"]}
"""

    await cl.Message(content=md).send()


@cl.on_chat_start
async def on_chat_start():
    session_id = str(uuid.uuid4())
    cl.user_session.set("session_id", session_id)
    cl.user_session.set("debug_mode", True)

    settings = cl.ChatSettings([Switch(id="debug_mode", label="Debugger Mode", initial=True)])
    await settings.send()

    await cl.Message(
        content=(
            f"Connected to RAG API: `{API_BASE_URL}`\n"
            f"Session ID: `{session_id}`\n\n"
            "Tips:\n"
            "- Toggle **Debugger Mode** to show internal state after every answer\n"
            "- Click **Show State** to view state anytime\n"
            "- Type `/state` to dump full raw state as JSON\n"
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings):
    debug_mode = bool(settings.get("debug_mode", False))
    cl.user_session.set("debug_mode", debug_mode)
    await cl.Message(content=f"Debugger Mode is now **{'ON' if debug_mode else 'OFF'}**.").send()


@cl.action_callback("show_state")
async def on_show_state(action: cl.Action):
    session_id = cl.user_session.get("session_id")
    try:
        state = await call_state(session_id)
        await send_debug_panel(session_id, state, title="State Snapshot")
    except httpx.HTTPError as e:
        await cl.Message(content=f"State fetch failed: `{e}`").send()


@cl.on_message
async def on_message(message: cl.Message):
    session_id = cl.user_session.get("session_id")
    debug_mode = bool(cl.user_session.get("debug_mode", False))
    text = (message.content or "").strip()

    if text.lower() == "/state":
        try:
            state = await call_state(session_id)
            await cl.Message(content=f"```json\n{pretty(state)}\n```").send()
        except httpx.HTTPError as e:
            await cl.Message(content=f"State fetch failed: `{e}`").send()
        return

    # ✅ FIX: Action requires payload in your Chainlit version
    actions = [cl.Action(name="show_state", payload={"action": "show_state"}, label="Show State")]

    thinking = cl.Message(content="Thinking…", actions=actions)
    await thinking.send()

    try:
        answer = await call_query(session_id, text)
        thinking.content = answer or "(empty response)"
        await thinking.update()

        if debug_mode:
            state = await call_state(session_id)
            await send_debug_panel(session_id, state, title="Post-turn Debug Panel")

    except httpx.HTTPError as e:
        thinking.content = f"Query failed: `{e}`"
        await thinking.update()
