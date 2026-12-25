from __future__ import annotations

from ...config import settings
from ...services.sources.factory import get_source
from ..state import GraphState, mark_degraded, set_progress


def run(state: GraphState) -> GraphState:
    set_progress(state, "Ищем статьи")
    source = get_source(state.get("mode", "test"))
    papers, chunks = source.search_with_chunks(
        state.get("search_query_en") or state["user_query"],
        state.get("period"),
        state.get("categories"),
        settings.max_papers,
        settings.top_k_chunks,
    )
    state["retrieved_papers"] = papers
    state["retrieved_chunks"] = chunks
    state["sources_searched"] = len(papers)
    search_index = getattr(source, "search_index", None)
    if search_index is not None and not search_index.dense_available:
        mark_degraded(
            state,
            "DENSE_UNAVAILABLE",
            "Dense-индекс недоступен; поиск выполнен по BM25.",
        )
    return state
