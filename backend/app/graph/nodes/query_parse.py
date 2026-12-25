from __future__ import annotations

import logging
import time

from langchain_core.prompts import ChatPromptTemplate

from ...utils.llm import get_chat_model, llm_is_configured
from ..state import GraphState, mark_degraded, set_progress

logger = logging.getLogger(__name__)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Translate the user's scientific search question into concise English keywords. "
            "Return only the translated search question, without explanation. Do not invent filters.",
        ),
        ("human", "{question}"),
    ]
)


def run(state: GraphState) -> GraphState:
    set_progress(state, "Переводим запрос")
    if not llm_is_configured():
        state["search_query_en"] = state["user_query"]
        mark_degraded(state, "LLM_UNAVAILABLE", "Перевод запроса отключён.")
        return state

    deadline = state.get("deadline_monotonic")
    if deadline is not None and time.monotonic() >= deadline:
        state["search_query_en"] = state["user_query"]
        mark_degraded(state, "QUERY_TIMEOUT", "Перевод запроса пропущен по дедлайну.")
        state["error_code"] = "QUERY_TIMEOUT"
        return state

    try:
        logger.info("LLM attempt: query translation")
        response = (_PROMPT | get_chat_model()).invoke(
            {"question": state["user_query"]}
        )
    except Exception:
        logger.exception("LLM query translation failed; using the original query")
        state["search_query_en"] = state["user_query"]
        mark_degraded(state, "LLM_UNAVAILABLE", "Перевод запроса не выполнен.")
        return state
    state["search_query_en"] = str(response.content).strip() or state["user_query"]
    return state
