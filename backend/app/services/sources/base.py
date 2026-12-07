from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PaperSource(ABC):
    @abstractmethod
    def search(
        self,
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Return normalized paper records for a query."""

    def search_with_chunks(
        self,
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        papers = self.search(query, period, categories, max_papers, top_k)
        chunks = self.get_chunks(
            [str(paper["arxiv_id"]) for paper in papers],
            query,
            period,
            categories,
            max_papers,
            top_k,
        )
        return papers, chunks

    @abstractmethod
    def get_chunks(
        self,
        paper_ids: list[str],
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Return ranked chunks for selected papers."""
