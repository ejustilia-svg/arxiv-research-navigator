from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from openai import LengthFinishReasonError

from ...schemas import TableRow
from ...utils.llm import get_chat_model, llm_is_configured
from ..state import GraphState

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Извлеки из фрагментов этой статьи все пять полей сравнительной таблицы: "
            "task (задача), method (метод), datasets (датасеты), metrics (метрики) и "
            "result (основной численный или качественный итог). "
            "Используй только данные, дословно подтвержденные фрагментами. "
            "В citation_indices укажи 1-based индексы всех фрагментов с подтверждением. "
            "Не выдумывай значения или индексы. Если поле неизвестно, используй пустую строку "
            "для task/result и пустой список для datasets/metrics.",
        ),
        ("human", "Вопрос: {question}\n\nФрагменты:\n{context}"),
    ]
)


def run(state: GraphState) -> GraphState:
    chunks = state.get("retrieved_chunks", [])
    if not chunks or not llm_is_configured():
        state["table"] = []
        state.setdefault("unverified_flags", []).append(
            "Таблица не извлечена: нет подтверждённых данных или не настроен LLM."
        )
        return state

    structured_llm = get_chat_model().with_structured_output(TableRow)
    chain = _PROMPT | structured_llm
    chunks_by_paper: dict[str, list[tuple[int, dict]]] = {}
    for index, chunk in enumerate(chunks, start=1):
        chunks_by_paper.setdefault(str(chunk.get("arxiv_id", "")), []).append(
            (index, chunk)
        )

    rows = []
    for paper in state.get("retrieved_papers", [])[:5]:
        arxiv_id = str(paper.get("arxiv_id", ""))
        paper_chunks = chunks_by_paper.get(arxiv_id, [])[:5]
        if not paper_chunks:
            continue
        context = "\n\n".join(
            f"[{index}] {str(chunk.get('text', ''))[:3000]}\nURL: {chunk.get('url', '')}"
            for index, chunk in paper_chunks
        )
        try:
            row: TableRow = chain.invoke(
                {"question": state["user_query"], "context": context}
            )
        except LengthFinishReasonError:
            state.setdefault("unverified_flags", []).append(
                f"Не удалось извлечь таблицу для {arxiv_id}: превышена максимальная длина ответа."
            )
            continue
        except Exception as error:
            state.setdefault("unverified_flags", []).append(
                f"Не удалось извлечь таблицу для {arxiv_id}: {error}"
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
