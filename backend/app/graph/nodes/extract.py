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
from ..state import GraphState, mark_degraded, set_progress

MAX_EXTRACTION_CALLS = 5
logger = logging.getLogger(__name__)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract a comparison-table row for one scientific paper from its fragments. "
            "Fill the five fields:\n"
            "- task: the research task or problem the paper addresses "
            "(e.g., QA, RAG, token classification).\n"
            "- method: the unique method or approach the authors use for this task — "
            "what exactly do they build or experiment with?\n"
            "- datasets: datasets and benchmarks the experiments are run on.\n"
            "- metrics: metrics used to evaluate the results.\n"
            "- result: the main numeric or qualitative outcome — did the method succeed?\n\n"
            "LANGUAGE RULE (critical): all values MUST be in the language of the fragments (English). "
            "Copy values verbatim from the fragments where possible; for task and method, "
            "minimally rephrase in English rather than paraphrasing loosely. "
            "Do NOT translate anything into Russian or any other language.\n\n"
            "EVIDENCE RULE: use only data explicitly supported by the fragments. "
            "In citation_indices list the 1-based indices of every fragment that supports the values. "
            "Never invent values or indices. If a field is unknown, use an empty string for "
            "task/result and an empty list for datasets/metrics."
        ),
        ("human", "Research question: {question}\n\nFragments:\n{context}"),
    ]
)

def run(state: GraphState) -> GraphState:
    set_progress(state, "Извлекаем таблицу")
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
    papers = state.get("retrieved_papers", [])[:MAX_EXTRACTION_CALLS]
    total = len(papers)
    for paper_index, paper in enumerate(papers, start=1):
        set_progress(
            state,
            f"Извлекаем таблицу (статья {paper_index} из {total})",
            {"article": paper_index, "total": total},
        )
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
