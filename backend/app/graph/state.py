from __future__ import annotations

from typing import Any, Literal, TypedDict


class GraphState(TypedDict):
    user_query: str
    mode: Literal["test", "production"]
    period: dict[str, str] | None
    categories: list[str] | None
    search_query_en: str
    retrieved_papers: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    sources_searched: int
    answer: str
    review: str
    claims: list[dict[str, Any]]
    table: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    unverified_flags: list[str]
