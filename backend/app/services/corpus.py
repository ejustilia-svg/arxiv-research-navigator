from __future__ import annotations

import json
from functools import lru_cache
from typing import Any
from pathlib import Path

import pandas as pd

from ..config import settings


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if hasattr(value, "item"):
        value = value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    if value is None or bool(pd.isna(value)):
        return None
    return value


@lru_cache(maxsize=4)
def load_papers(path: str | None = None) -> list[dict[str, Any]]:
    papers_path = Path(path) if path else settings.papers_path
    if not papers_path.exists():
        raise FileNotFoundError(
            f"Metadata corpus not found: {papers_path}. "
            "Restore data/processed/papers.parquet before querying."
        )
    frame = pd.read_parquet(papers_path)
    papers = []
    for row in frame.to_dict(orient="records"):
        paper = {key: _plain(value) for key, value in row.items()}
        if paper.get("arxiv_id"):
            papers.append(paper)
    return papers


@lru_cache(maxsize=4)
def load_chunks(path: str | None = None) -> list[dict[str, Any]]:
    chunks_path = Path(path) if path else settings.chunks_path
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Full-text chunks not found: {chunks_path}. "
            "Run `python scripts/collect.py fulltext` to build them."
        )
    with chunks_path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]
