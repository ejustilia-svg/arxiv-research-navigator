from __future__ import annotations

from ...config import settings
from ...services.sources.factory import get_source
from ..state import GraphState


def run(state: GraphState) -> GraphState:
    source = get_source(state.get("mode", "test"))
    paper_ids = [str(paper["arxiv_id"]) for paper in state.get("retrieved_papers", [])]
    state["retrieved_chunks"] = source.get_chunks(
        paper_ids,
        state.get("search_query_en") or state["user_query"],
        state.get("period"),
        state.get("categories"),
        settings.max_papers,
        settings.top_k_chunks,
    )
    return state