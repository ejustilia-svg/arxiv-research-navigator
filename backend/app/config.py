from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return min(max(value, minimum), maximum)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("ARXIV_DATA_DIR") or PROJECT_ROOT / "data")
    neuraldeep_base_url: str = os.getenv("NEURALDEEP_BASE_URL", "")
    neuraldeep_api_key: str = os.getenv("NEURALDEEP_API_KEY", "")
    neuraldeep_model: str = os.getenv("NEURALDEEP_MODEL", "")
    neuraldeep_max_completion_tokens: int = _bounded_int(
        "NEURALDEEP_MAX_COMPLETION_TOKENS", 16384, 1024, 32768
    )
    embedding_model: str = os.getenv(
        "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_batch_size: int = _bounded_int("EMBEDDING_BATCH_SIZE", 128, 1, 512)
    embedding_threads: int = _bounded_int("EMBEDDING_THREADS", 4, 1, 16)
    top_k_chunks: int = _bounded_int("RAG_TOP_K", 8, 1, 12)
    max_papers: int = _bounded_int("RAG_MAX_PAPERS", 20, 1, 100)
    production_stub_count: int = _bounded_int("PRODUCTION_STUB_COUNT", 10, 1, 100)

    @property
    def papers_path(self) -> Path:
        return self.data_dir / "processed" / "papers.parquet"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "processed" / "chunks.jsonl"

    @property
    def chunk_index_path(self) -> Path:
        return self.data_dir / "processed" / "chunks.faiss"

    @property
    def chunk_index_manifest_path(self) -> Path:
        return self.data_dir / "processed" / "chunks.faiss.json"


settings = Settings()
