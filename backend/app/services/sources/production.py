from __future__ import annotations

from typing import Any

from .base import PaperSource


class ProductionSource(PaperSource):
    """Placeholder source; real web search is not implemented yet."""

    def __init__(self, stub_count: int = 10):
        self.stub_count = max(0, stub_count)

    def search(
        self,
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        count = min(self.stub_count, max(0, max_papers))
        return [
            {
                "arxiv_id": f"stub-{index}",
                "title": f"[STUB] Paper {index} on {query}",
                "abstract": "Заглушка. Реальный поиск в интернете будет добавлен позже.",
                "authors": [],
                "url": f"https://arxiv.org/abs/stub-{index}",
                "published": None,
                "categories": categories or [],
                "citations": 0,
                "venue": "Заглушка",
                "tldr": "Поиск в интернете ещё не подключён.",
                "license": "other",
                "html_url": f"https://arxiv.org/abs/stub-{index}",
                "pdf_url": f"https://arxiv.org/pdf/stub-{index}",
                "source": "stub",
            }
            for index in range(1, count + 1)
        ]

    def get_chunks(
        self,
        paper_ids: list[str],
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        return [
            {
                "arxiv_id": paper_id,
                "chunk_id": f"{paper_id}#stub",
                "type": "paragraph",
                "section": "Заглушка",
                "text": (
                    f"Заглушка фрагмента для статьи {paper_id}. "
                    "Текст из интернета пока не загружается."
                ),
                "url": f"https://arxiv.org/abs/{paper_id}#stub",
                "source": "stub",
            }
            for paper_id in paper_ids[:max(0, max_papers)]
        ]