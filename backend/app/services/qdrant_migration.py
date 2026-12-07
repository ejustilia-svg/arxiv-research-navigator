from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np


def iter_qdrant_point_batches(
    index: Any,
    chunks: list[dict[str, Any]],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    if batch_size < 1:
        raise ValueError("Batch size must be greater than zero.")
    if int(index.ntotal) != len(chunks):
        raise ValueError("FAISS vector count does not match the chunk count.")

    for start in range(0, len(chunks), batch_size):
        count = min(batch_size, len(chunks) - start)
        vectors = np.asarray(index.reconstruct_n(start, count), dtype=np.float32)
        if vectors.shape != (count, int(index.d)):
            raise ValueError("FAISS returned vectors with an unexpected shape.")
        if not np.isfinite(vectors).all():
            raise ValueError("FAISS contains non-finite vectors.")

        points = []
        for offset, chunk in enumerate(chunks[start : start + count]):
            chunk_id = str(chunk.get("chunk_id") or "")
            text = chunk.get("text")
            if not chunk_id or not isinstance(text, str) or not text:
                raise ValueError("Every point requires a chunk_id and non-empty text.")
            points.append(
                {
                    "id": start + offset,
                    "vector": vectors[offset].tolist(),
                    "payload": {"chunk_id": chunk_id, "text": text},
                }
            )
        yield points
