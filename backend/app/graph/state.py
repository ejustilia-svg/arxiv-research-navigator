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
    degraded: bool
    error_code: str | None
    deadline_monotonic: float | None


def mark_degraded(state: GraphState, code: str, message: str) -> None:
    state["degraded"] = True
    if not state.get("error_code"):
        state["error_code"] = code
    state.setdefault("unverified_flags", []).append(f"{code}: {message}")
