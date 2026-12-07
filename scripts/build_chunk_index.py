from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastembed import TextEmbedding

from app.config import settings
from app.services.corpus import load_chunks
from app.services.vector_index import build_faiss_index


def main() -> None:
    chunks = load_chunks(str(settings.chunks_path))
    embed_model = TextEmbedding(
        model_name=settings.embedding_model,
        threads=settings.embedding_threads,
    )
    count, dimension = build_faiss_index(
        chunks,
        embed_model,
        settings.chunk_index_path,
        settings.chunk_index_manifest_path,
        settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        parallel=None,
    )
    print(f"Indexed {count} chunks, dim={dimension}")


if __name__ == "__main__":
    main()
