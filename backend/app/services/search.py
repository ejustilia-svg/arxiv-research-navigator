from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from typing import Any

import faiss
import numpy as np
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
    def __init__(
        self,
        papers: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        *,
        faiss_index: Any | None = None,
        indexed_chunk_ids: list[str] | None = None,
        embed_model: Any | None = None,
        candidate_k: int = 200,
    ):
        self.papers = papers
        self.chunks = [chunk for chunk in chunks if chunk.get("text")]
        self.paper_by_id = {str(paper["arxiv_id"]): paper for paper in papers}
        self.chunk_index = self._make_index(
            [str(chunk["text"]) for chunk in self.chunks]
        )
        self.faiss_index = faiss_index
        self.embed_model = embed_model
        self.dense_available = faiss_index is not None
        self.candidate_k = max(1, candidate_k)
        if faiss_index is not None:
            current_ids = [str(chunk.get("chunk_id") or "") for chunk in self.chunks]
            if indexed_chunk_ids != current_ids:
                raise ValueError("FAISS chunk IDs do not match the in-memory corpus.")
            if faiss_index.ntotal != len(self.chunks):
                raise ValueError("FAISS vector count does not match the chunk corpus.")
            if embed_model is None:
                raise ValueError("An embedding model is required with a FAISS index.")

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
        if not query.strip() or (not terms and self.faiss_index is None):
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

        eligible = [
            i
            for i, chunk in enumerate(self.chunks)
            if str(chunk.get("arxiv_id", "")) in allowed
        ]
        if not eligible:
            return [], []

        chunk_scores = (
            self.chunk_index.get_scores(terms)
            if terms and self.chunk_index is not None
            else np.zeros(len(self.chunks), dtype=np.float32)
        )
        query_terms = set(terms)
        pool_size = max(self.candidate_k, top_k)
        bm25_ranked = sorted(
            (
                index
                for index in eligible
                if query_terms.intersection(tokenize(str(self.chunks[index]["text"])))
            ),
            key=lambda index: chunk_scores[index],
            reverse=True,
        )[:pool_size]

        dense_ranked: list[int] = []
        if self.faiss_index is not None:
            query_embeddings = list(self.embed_model.query_embed(query))
            if len(query_embeddings) != 1:
                raise ValueError("Query embedding must contain exactly one vector.")
            query_vector = np.asarray(query_embeddings, dtype=np.float32)
            if query_vector.ndim == 1:
                query_vector = query_vector.reshape(1, -1)
            if query_vector.ndim != 2 or query_vector.shape[1] != self.faiss_index.d:
                raise ValueError(
                    "Query embedding dimension does not match FAISS index."
                )
            if not np.isfinite(query_vector).all():
                raise ValueError("Query embedding contains non-finite values.")
            faiss.normalize_L2(query_vector)
            _, dense_indices = self.faiss_index.search(query_vector, len(self.chunks))
            dense_ranked = [
                int(index)
                for index in dense_indices[0]
                if index >= 0
                and str(self.chunks[int(index)].get("arxiv_id", "")) in allowed
            ][:pool_size]

        fused_scores: dict[int, float] = defaultdict(float)
        rrf_constant = 60
        for ranked_indices in (bm25_ranked, dense_ranked):
            for rank, index in enumerate(ranked_indices, start=1):
                fused_scores[index] += 1.0 / (rrf_constant + rank)
        if not fused_scores:
            return [], []

        paper_chunk_scores: dict[str, list[float]] = defaultdict(list)
        for index, score in fused_scores.items():
            paper_chunk_scores[str(self.chunks[index]["arxiv_id"])].append(score)
        paper_scores = {
            paper_id: sum(sorted(scores, reverse=True)[:3])
            for paper_id, scores in paper_chunk_scores.items()
        }
        selected_ids = list(
            paper_id
            for paper_id, _ in sorted(
                paper_scores.items(), key=lambda item: item[1], reverse=True
            )[:max_papers]
        )
        selected_set = set(selected_ids)
        ranked_chunks = sorted(
            (
                index
                for index in fused_scores
                if str(self.chunks[index]["arxiv_id"]) in selected_set
            ),
            key=lambda index: fused_scores[index],
            reverse=True,
        )[:top_k]
        chunks = [self.chunks[index] for index in ranked_chunks]

        found_ids = list(dict.fromkeys(str(chunk["arxiv_id"]) for chunk in chunks))
        retrieved_papers = [
            self.paper_by_id[paper_id]
            for paper_id in found_ids
            if paper_id in self.paper_by_id
        ]
        return retrieved_papers, chunks
