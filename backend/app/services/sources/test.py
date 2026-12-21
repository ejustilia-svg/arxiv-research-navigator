from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding

from ...config import settings
from ...services.corpus import load_chunks, load_papers
from ...services.search import BM25Search
from ...services.vector_index import load_faiss_index
from .base import PaperSource


@lru_cache(maxsize=4)
def _load_search(
    papers_path: str,
    chunks_path: str,
    index_path: str,
    manifest_path: str,
    model_name: str,
    threads: int,
) -> BM25Search:
    chunks = load_chunks(chunks_path)
    try:
        faiss_index = load_faiss_index(
            chunks,
            Path(index_path),
            Path(manifest_path),
            model_name,
        )
    except (FileNotFoundError, ValueError):
        faiss_index = None
        embed_model = None
    else:
        embed_model = TextEmbedding(model_name=model_name, threads=threads)
    return BM25Search(
        load_papers(papers_path),
        chunks,
        faiss_index=faiss_index,
        indexed_chunk_ids=[
            str(chunk["chunk_id"]) for chunk in chunks if chunk.get("text")
        ],
        embed_model=embed_model,
    )


class TestSource(PaperSource):
    def __init__(
        self,
        papers_path: Path,
        chunks_path: Path,
        *,
        search_index: BM25Search | None = None,
    ):
        self.search_index = search_index or _load_search(
            str(papers_path),
            str(chunks_path),
            str(settings.chunk_index_path),
            str(settings.chunk_index_manifest_path),
            settings.embedding_model,
            settings.embedding_threads,
        )

    @staticmethod
    def _paper_record(paper: dict[str, Any]) -> dict[str, Any]:
        return {
            "arxiv_id": str(paper["arxiv_id"]),
            "title": paper.get("title", ""),
            "abstract": paper.get("abstract", ""),
            "authors": paper.get("authors") or [],
            "url": paper.get("html_url") or paper.get("abs_url") or "",
            "published": paper.get("published"),
            "categories": paper.get("categories") or [],
            "citations": paper.get("citation_count") or 0,
            "venue": paper.get("venue") or "Не указано",
            "tldr": paper.get("tldr") or paper.get("abstract") or "",
            "license": "cc" if paper.get("open_license") else "other",
            "html_url": paper.get("html_url") or paper.get("abs_url") or "",
            "pdf_url": paper.get("pdf_url") or "",
            "source": "corpus",
        }

    def search(
        self,
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        papers, _ = self.search_index.search(
            query,
            period=period,
            categories=categories,
            top_k=top_k,
            max_papers=max_papers,
        )
        return [self._paper_record(paper) for paper in papers]

    def search_with_chunks(
        self,
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        papers, chunks = self.search_index.search(
            query,
            period=period,
            categories=categories,
            top_k=top_k,
            max_papers=max_papers,
        )
        return [self._paper_record(paper) for paper in papers], chunks

    def get_chunks(
        self,
        paper_ids: list[str],
        query: str,
        period: dict[str, str] | None,
        categories: list[str] | None,
        max_papers: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not paper_ids:
            return []
        _, chunks = self.search_index.search(
            query,
            period=period,
            categories=categories,
            top_k=top_k,
            max_papers=max_papers,
        )
        selected_ids = set(paper_ids)
        return [chunk for chunk in chunks if str(chunk.get("arxiv_id")) in selected_ids]
