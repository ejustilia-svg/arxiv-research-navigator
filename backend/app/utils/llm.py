from __future__ import annotations

from langchain_openai import ChatOpenAI

from ..config import settings


def llm_is_configured() -> bool:
    return all(
        (
            settings.neuraldeep_api_key,
            settings.neuraldeep_base_url,
            settings.neuraldeep_model,
        )
    )


def get_chat_model() -> ChatOpenAI:
    if not llm_is_configured():
        raise RuntimeError(
            "Set NEURALDEEP_API_KEY, NEURALDEEP_BASE_URL and NEURALDEEP_MODEL to enable LLM nodes."
        )
    return ChatOpenAI(
        base_url=settings.neuraldeep_base_url,
        api_key=settings.neuraldeep_api_key,
        model=settings.neuraldeep_model,
        temperature=0,
        max_completion_tokens=settings.neuraldeep_max_completion_tokens,
    )
