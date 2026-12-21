from __future__ import annotations

import logging
from functools import lru_cache

import httpx
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APITimeoutError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import ValidationError

from ..config import settings

logger = logging.getLogger(__name__)


def llm_is_configured() -> bool:
    return all(
        (
            settings.neuraldeep_api_key,
            settings.neuraldeep_base_url,
            settings.neuraldeep_model,
        )
    )


@lru_cache(maxsize=1)
def _get_http_client() -> httpx.Client:
    def log_request(request: httpx.Request) -> None:
        logger.info("LLM HTTP attempt: %s %s", request.method, request.url.host)

    return httpx.Client(
        timeout=httpx.Timeout(
            settings.llm_timeout_seconds,
            connect=settings.llm_connect_timeout_seconds,
        ),
        event_hooks={"request": [log_request]},
    )


def get_chat_model() -> ChatOpenAI:
    if not llm_is_configured():
        raise RuntimeError(
            "Set NEURALDEEP_API_KEY, NEURALDEEP_BASE_URL and NEURALDEEP_MODEL to enable LLM nodes."
        )
    logger.info(
        "Creating LLM client (timeout=%ss, retries=%s, retry backoff=%ss)",
        settings.llm_timeout_seconds,
        settings.llm_max_retries,
        settings.llm_retry_backoff_seconds,
    )
    return ChatOpenAI(
        base_url=settings.neuraldeep_base_url,
        api_key=settings.neuraldeep_api_key,
        model=settings.neuraldeep_model,
        temperature=0,
        max_completion_tokens=settings.neuraldeep_max_completion_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        http_client=_get_http_client(),
    )


def llm_error_code(error: Exception) -> str:
    if isinstance(error, (APITimeoutError, TimeoutError)):
        return "LLM_TIMEOUT"
    if isinstance(error, (ValidationError, LengthFinishReasonError)):
        return "LLM_BAD_RESPONSE"
    if isinstance(error, (APIConnectionError, RateLimitError)):
        return "LLM_UNAVAILABLE"
    return "LLM_UNAVAILABLE"
