from __future__ import annotations

import json
import logging
import time

from langchain_core.prompts import ChatPromptTemplate
from openai import (
    APIConnectionError,
    APITimeoutError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

from ...utils.llm import get_chat_model, llm_error_code, llm_is_configured
from ..state import GraphState, mark_degraded

logger = logging.getLogger(__name__)

TABLE_FIELDS = ("task", "method", "datasets", "metrics", "result")
LIST_FIELDS = ("datasets", "metrics")


class _RowTranslation(BaseModel):
    row_index: int = Field(description="Индекс строки таблицы, начиная с 0")
    task: str = ""
    method: str = ""
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    result: str = ""


class _TableTranslation(BaseModel):
    rows: list[_RowTranslation] = Field(default_factory=list)


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a translator for a scientific paper comparison table. "
            "Translate each cell value from English into Russian."
            "Rules:"
            "1. Keep dataset names, metric names, method names, model names, "
            "numbers, equations and abbreviations exactly as-is (e.g. F1, EM, QASPER, BERT)."
            "2. Translate natural language text (task, method descriptions, result) faithfully. "
            "Do not add, remove or improve any information."
            "3. Return a translation for every row index given; do not skip rows."
            "4. Keep list fields (datasets, metrics) as lists of the same length and order.",
        ),
        ("human", "Строки таблицы в JSON:\n{rows_json}"),
    ]
)


def _original_display(row: dict) -> dict[str, object]:
    return {field: row.get(field, [] if field in LIST_FIELDS else "") for field in TABLE_FIELDS}


def run(state: GraphState) -> GraphState:
    rows = state.get("table", [])
    for row in rows:
        row.setdefault("display", _original_display(row))
    if not rows:
        return state

    deadline = state.get("deadline_monotonic")
    if deadline is not None and time.monotonic() >= deadline:
        mark_degraded(
            state,
            "TRANSLATION_UNAVAILABLE",
            "Перевод таблицы пропущен по общему дедлайну; показаны оригинальные формулировки.",
        )
        return state

    if not llm_is_configured():
        mark_degraded(
            state,
            "LLM_UNAVAILABLE",
            "Перевод таблицы недоступен: LLM не настроен; показаны оригинальные формулировки.",
        )
        return state

    payload = [
        {"row_index": index, **_original_display(row)}
        for index, row in enumerate(rows)
    ]
    try:
        structured_llm = get_chat_model().with_structured_output(_TableTranslation)
        response: _TableTranslation = (_PROMPT | structured_llm).invoke(
            {"rows_json": json.dumps(payload, ensure_ascii=False, indent=2)}
        )
    except (
        LengthFinishReasonError,
        APITimeoutError,
        APIConnectionError,
        RateLimitError,
        ValidationError,
        TimeoutError,
    ) as error:
        logger.exception("LLM table translation failed")
        mark_degraded(
            state,
            llm_error_code(error),
            "Перевод таблицы не выполнен; показаны оригинальные формулировки.",
        )
        return state
    except Exception:
        logger.exception("Unexpected table translation failure")
        mark_degraded(
            state,
            "LLM_UNAVAILABLE",
            "Перевод таблицы не выполнен; показаны оригинальные формулировки.",
        )
        return state

    by_index = {item.row_index: item for item in response.rows}
    for index, row in enumerate(rows):
        translation = by_index.get(index)
        if translation is None:
            continue  
        display: dict[str, object] = {}
        for field in TABLE_FIELDS:
            original = row.get(field, [] if field in LIST_FIELDS else "")
            translated = getattr(translation, field)
            if field in LIST_FIELDS:
                values = list(translated)[: len(original)]
                values += list(original)[len(values):]
                display[field] = values
            else:
                display[field] = translated.strip() or original
        row["display"] = display
    return state
