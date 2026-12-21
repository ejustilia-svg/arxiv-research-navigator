from __future__ import annotations

import logging
import time

from langchain_core.prompts import ChatPromptTemplate
from openai import (
    APIConnectionError,
    APITimeoutError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import ValidationError

from ...schemas import TableRow
from ...utils.llm import get_chat_model, llm_error_code, llm_is_configured
from ..state import GraphState, mark_degraded

MAX_EXTRACTION_CALLS = 5
logger = logging.getLogger(__name__)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Извлеки из фрагментов этой статьи все пять полей сравнительной таблицы: "
            "task (задача), method (метод), datasets (датасеты), metrics (метрики) и "
            "result (основной численный или качественный итог). "
            "Используй только данные, дословно подтвержденные фрагментами. "
            "В citation_indices укажи 1-based индексы всех фрагментов с подтверждением. "
            "Не выдумывай значения или индексы. Если поле неизвестно, используй пустую строку для task/result и пустой список для datasets/metrics."
            "Ячейки таблицы заполняй на русском языке. Переводи оригинал правильно, не выдумывай новую информацию.",
        ),
        ("human", "Вопрос: {question}\n\nФрагменты:\n{context}"),
    ]
)


def run(state: GraphState) -> GraphState:
    chunks = state.get("retrieved_chunks", [])
    if not chunks or not llm_is_configured():
        state["table"] = []
        mark_degraded(
            state,
            "LLM_UNAVAILABLE",
            "Таблица не извлечена: нет фрагментов или LLM не настроен.",
        )
        return state

    try:
        structured_llm = get_chat_model().with_structured_output(TableRow)
        chain = _PROMPT | structured_llm
    except Exception:
        logger.exception("LLM table extraction client initialization failed")
        state["table"] = []
        mark_degraded(
            state,
            "LLM_UNAVAILABLE",
            "Не удалось инициализировать извлечение таблицы; статьи сохранены.",
        )
        return state
    chunks_by_paper: dict[str, list[tuple[int, dict]]] = {}
    for index, chunk in enumerate(chunks, start=1):
        chunks_by_paper.setdefault(str(chunk.get("arxiv_id", "")), []).append(
            (index, chunk)
        )

    rows = []
    for paper in state.get("retrieved_papers", [])[:MAX_EXTRACTION_CALLS]:
        deadline = state.get("deadline_monotonic")
        if deadline is not None and time.monotonic() >= deadline:
            mark_degraded(
                state,
                "QUERY_TIMEOUT",
                "Извлечение таблицы остановлено по общему дедлайну; сохранён частичный результат.",
            )
            break
        arxiv_id = str(paper.get("arxiv_id", ""))
        paper_chunks = chunks_by_paper.get(arxiv_id, [])[:5]
        if not paper_chunks:
            continue
        context = "\n\n".join(
            f"[{index}] {str(chunk.get('text', ''))[:3000]}\nURL: {chunk.get('url', '')}"
            for index, chunk in paper_chunks
        )
        try:
            logger.info("LLM attempt: table extraction for %s", arxiv_id)
            row: TableRow = chain.invoke(
                {"question": state["user_query"], "context": context}
            )
        except (
            LengthFinishReasonError,
            APITimeoutError,
            APIConnectionError,
            RateLimitError,
            ValidationError,
            TimeoutError,
        ) as error:
            code = llm_error_code(error)
            logger.exception("LLM table extraction failed for %s", arxiv_id)
            mark_degraded(
                state,
                code,
                f"Не удалось извлечь строку таблицы для {arxiv_id}; частичный результат сохранён.",
            )
            continue
        except Exception as error:
            logger.exception("Unexpected table extraction failure for %s", arxiv_id)
            mark_degraded(
                state,
                llm_error_code(error),
                f"Не удалось обработать строку таблицы для {arxiv_id}; частичный результат сохранён.",
            )
            continue
        rows.append(
            {
                **row.model_dump(),
                "arxiv_id": arxiv_id,
                "title": paper.get("title", ""),
            }
        )
    state["table"] = rows
    return state
