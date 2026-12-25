import logging
import time
from typing import cast

from langchain_core.prompts import ChatPromptTemplate
from openai import (
    APIConnectionError,
    APITimeoutError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import ValidationError

from ...config import settings
from ...schemas import AnswerOutput
from ...utils.llm import get_chat_model, llm_is_configured
from ..state import GraphState, mark_degraded, set_progress

logger = logging.getLogger(__name__)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты ассистент-исследователь. Отвечай на вопрос пользователя и пиши обзор на русском, используя только найденные фрагменты."
            "Каждое фактическое утверждение ответа связывай с индексом фрагмента."
            "В answer указывай источники в формате [1], используя те же индексы, что в citation_indices claims."
            "Для каждого claim верни точную дословную цитату evidence_quote на языке оригинала;"
            "она обязана полностью встречаться в указанном фрагменте. Не перефразируй цитату."
            "Не делай выводов, которых нет в источниках.",
        ),
        ("human", "Вопрос: {question}\n\nФрагменты:\n{context}"),
    ]
)


def run(state: GraphState) -> GraphState:
    set_progress(state, "Формируем ответ")
    chunks = state.get("retrieved_chunks", [])[: settings.top_k_chunks]
    state["citations"] = [
        {
            "index": index,
            "arxiv_id": chunk.get("arxiv_id"),
            "chunk_id": chunk.get("chunk_id"),
            "section": chunk.get("section", ""),
            "url": chunk.get("url", ""),
            "text": chunk.get("text", ""),
        }
        for index, chunk in enumerate(chunks, start=1)
    ]

    if not chunks:
        state["answer"] = (
            "В корпусе не найдено подходящих фрагментов. Проверьте период, категории или загрузите полный текст корпуса."
        )
        state["review"] = ""
        state["claims"] = []
        return state

    if not llm_is_configured():
        state["answer"] = (
            "Найдены фрагменты по запросу, но для генерации связного ответа нужно настроить NEURALDEEP_API_KEY, NEURALDEEP_BASE_URL и NEURALDEEP_MODEL."
        )
        state["review"] = ""
        state["claims"] = []
        mark_degraded(state, "LLM_UNAVAILABLE", "Ответ оставлен без генерации LLM.")
        return state

    deadline = state.get("deadline_monotonic")
    if deadline is not None and time.monotonic() >= deadline:
        state["answer"] = (
            "Генерация ответа пропущена: общий дедлайн обработки запроса истёк. "
            "Найденные статьи и цитаты сохранены."
        )
        state["review"] = ""
        state["claims"] = []
        mark_degraded(state, "QUERY_TIMEOUT", "Ответ не сгенерирован по дедлайну.")
        state["error_code"] = "QUERY_TIMEOUT"
        return state

    context = "\n\n".join(
        f"[{index}] {str(chunk.get('text', ''))[:2500]}\nURL: {chunk.get('url', '')}"
        for index, chunk in enumerate(chunks, start=1)
    )
    try:
        logger.info("LLM attempt: answer generation")
        structured_llm = get_chat_model().with_structured_output(AnswerOutput)
        response = cast(
            AnswerOutput,
            (_PROMPT | structured_llm).invoke(
                {
                    "question": state["user_query"],
                    "context": context,
                }
            ),
        )
    except (
        LengthFinishReasonError,
        APITimeoutError,
        APIConnectionError,
        RateLimitError,
        ValidationError,
        TimeoutError,
    ) as error:
        from ...utils.llm import llm_error_code

        logger.exception("LLM answer generation failed")
        code = llm_error_code(error)
        state["answer"] = (
            "Не удалось сформировать связный ответ из-за временной ошибки LLM. "
            "Найденные статьи и проверяемые цитаты сохранены. Повторите запрос позже."
        )
        state["review"] = ""
        state["claims"] = []
        mark_degraded(
            state, code, "Ответ не сформирован; найденные источники сохранены."
        )
        return state
    except Exception:
        logger.exception("Unexpected LLM answer generation failure")
        state["answer"] = (
            "Не удалось обработать ответ модели. Найденные статьи и проверяемые "
            "цитаты сохранены; повторите запрос позже."
        )
        state["review"] = ""
        state["claims"] = []
        mark_degraded(
            state,
            "LLM_UNAVAILABLE",
            "Ответ модели не обработан; найденные источники сохранены.",
        )
        return state

    state["answer"] = response.answer
    state["review"] = response.review
    state["claims"] = [claim.model_dump() for claim in response.claims]
    return state
