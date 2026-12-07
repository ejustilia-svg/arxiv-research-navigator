from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from ...utils.llm import get_chat_model, llm_is_configured
from ..state import GraphState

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
    if not llm_is_configured():
        state["search_query_en"] = state["user_query"]
        return state

    response = (_PROMPT | get_chat_model()).invoke({"question": state["user_query"]})
    state["search_query_en"] = str(response.content).strip() or state["user_query"]
    return state
