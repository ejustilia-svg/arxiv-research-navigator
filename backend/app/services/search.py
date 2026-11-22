from __future__ import annotations

import re
from datetime import date
from typing import Any

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _paper_date(paper: dict[str, Any]) -> date | None:
    published = paper.get("published")
    if not published:
        return None
    try:
        return date.fromisoformat(str(published)[:10])
    except ValueError:
        return None


class BM25Search:
    def __init__(self, papers: list[dict[str, Any]], chunks: list[dict[str, Any]]):
        self.papers = papers
        self.chunks = [chunk for chunk in chunks if chunk.get("text")]
        self.paper_by_id = {str(paper["arxiv_id"]): paper for paper in papers}
        self.chunk_index = self._make_index(
            [str(chunk["text"]) for chunk in self.chunks]
        )

    @staticmethod
    def _make_index(documents: list[str]) -> BM25Okapi | None:
        tokenized = [tokenize(document) for document in documents]
        if not tokenized or not any(tokenized):
            return None
        return BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        *,
        period: dict[str, str] | None = None,
        categories: list[str] | None = None,
        top_k: int = 10,
        max_papers: int = 20,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        terms = tokenize(query)
        if not terms or self.chunk_index is None:
            return [], []

        from_date = (
            date.fromisoformat(period["from"])
            if period and period.get("from")
            else None
        )
        to_date = (
            date.fromisoformat(period["to"]) if period and period.get("to") else None
        )
        allowed: set[str] = set()
        for paper in self.papers:
            published = _paper_date(paper)
            paper_categories = paper.get("categories") or []
            if isinstance(paper_categories, str):
                paper_categories = [paper_categories]
            if from_date and (published is None or published < from_date):
                continue
            if to_date and (published is None or published > to_date):
                continue
            if categories and not set(categories).intersection(paper_categories):
                continue
            allowed.add(str(paper["arxiv_id"]))

        chunk_scores = self.chunk_index.get_scores(terms)
        query_terms = set(terms)
        matching_chunks = sorted(
            (
                i
                for i, chunk in enumerate(self.chunks)
                if str(chunk.get("arxiv_id", "")) in allowed
                and query_terms.intersection(tokenize(str(chunk["text"])))
            ),
            key=lambda index: chunk_scores[index],
            reverse=True,
        )
        selected_ids = list(
            dict.fromkeys(
                str(self.chunks[index]["arxiv_id"]) for index in matching_chunks
            )
        )[:max_papers]
        selected_set = set(selected_ids)
        ranked_chunks = [
            index
            for index in matching_chunks
            if str(self.chunks[index]["arxiv_id"]) in selected_set
        ][:top_k]
        chunks = [self.chunks[index] for index in ranked_chunks]

        found_ids = list(dict.fromkeys(str(chunk["arxiv_id"]) for chunk in chunks))
        retrieved_papers = [
            self.paper_by_id[paper_id]
            for paper_id in found_ids
            if paper_id in self.paper_by_id
        ]
        return retrieved_papers, chunks
