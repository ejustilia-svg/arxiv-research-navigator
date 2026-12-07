from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.services.corpus import load_chunks
from app.services.qdrant_migration import iter_qdrant_point_batches
from app.services.vector_index import indexable_chunks, load_faiss_index


def migrate(
    url: str,
    collection_name: str,
    batch_size: int,
    recreate: bool,
) -> None:
    from qdrant_client import QdrantClient, models

    chunks = indexable_chunks(load_chunks(str(settings.chunks_path)))
    index = load_faiss_index(
        chunks,
        settings.chunk_index_path,
        settings.chunk_index_manifest_path,
        settings.embedding_model,
    )
    if not chunks:
        raise ValueError("The chunk corpus is empty; nothing to migrate.")

    client = QdrantClient(url=url, trust_env=False)
    try:
        if client.collection_exists(collection_name):
            if not recreate:
                raise ValueError(
                    f"Collection {collection_name!r} already exists. "
                    "Use --recreate to replace it."
                )
            client.delete_collection(collection_name)

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=int(index.d),
                distance=models.Distance.COSINE,
            ),
        )

        total_batches = math.ceil(len(chunks) / batch_size)
        batches = iter_qdrant_point_batches(index, chunks, batch_size)
        for point_batch in tqdm(
            batches,
            total=total_batches,
            desc="Uploading points",
            unit="batch",
        ):
            client.upsert(
                collection_name=collection_name,
                points=[models.PointStruct(**point) for point in point_batch],
                wait=True,
            )

        count = client.count(collection_name=collection_name, exact=True).count
        if count != len(chunks):
            raise RuntimeError(f"Expected {len(chunks)} Qdrant points, found {count}.")

        stored = client.retrieve(
            collection_name=collection_name,
            ids=[0],
            with_payload=True,
        )
        expected = chunks[0]
        if (
            not stored
            or stored[0].payload.get("chunk_id") != expected["chunk_id"]
            or stored[0].payload.get("text") != expected["text"]
        ):
            raise RuntimeError("Qdrant point 0 payload does not match the corpus.")

        search = client.query_points(
            collection_name=collection_name,
            query=index.reconstruct(0).tolist(),
            limit=1,
            with_payload=True,
        )
        if not search.points:
            raise RuntimeError("Qdrant test search returned no points.")
        print(
            f"Migrated {count} points to {collection_name!r} "
            f"({int(index.d)} dimensions, cosine)."
        )
        print(
            "Test search: "
            f"id={search.points[0].id}, "
            f"chunk_id={search.points[0].payload.get('chunk_id')}, "
            f"score={search.points[0].score:.4f}"
        )
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate the validated FAISS chunk index to Qdrant."
    )
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--collection", default="arxiv_chunks")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection if it already exists.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be greater than zero")
    migrate(args.url, args.collection, args.batch_size, args.recreate)


if __name__ == "__main__":
    main()
