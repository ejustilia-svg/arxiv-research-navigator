from __future__ import annotations

from ...config import settings
from ...services.sources.factory import get_source
from ..state import GraphState


def run(state: GraphState) -> GraphState:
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
    return state
