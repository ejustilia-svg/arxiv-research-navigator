from __future__ import annotations

import hashlib
import json
from itertools import islice
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from tqdm import tqdm

INDEX_FORMAT_VERSION = 1


def indexable_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [chunk for chunk in chunks if chunk.get("text")]


def _chunk_ids(chunks: list[dict[str, Any]]) -> list[str]:
    ids = [str(chunk.get("chunk_id") or "") for chunk in chunks]
    if any(not chunk_id for chunk_id in ids):
        raise ValueError("Every indexed chunk must have a non-empty chunk_id.")
    if len(set(ids)) != len(ids):
        raise ValueError("Chunk IDs must be unique to preserve FAISS alignment.")
    return ids


def corpus_fingerprint(chunks: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk, chunk_id in zip(chunks, _chunk_ids(chunks)):
        digest.update(chunk_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(chunk["text"]).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_faiss_index(
    chunks: list[dict[str, Any]],
    embed_model: Any,
    index_path: Path,
    manifest_path: Path,
    model_name: str,
    batch_size: int = 256,
    parallel: int | None = None,
) -> tuple[int, int]:
    chunks = indexable_chunks(chunks)
    if not chunks:
        raise ValueError("No non-empty chunks were found to index.")

    ids = _chunk_ids(chunks)
    embeddings = iter(
        embed_model.embed(
            (str(chunk["text"]) for chunk in chunks),
            batch_size=batch_size,
            parallel=parallel,
        )
    )
    index = None
    processed = 0
    with tqdm(total=len(chunks), desc="Embedding chunks", unit="chunk") as progress:
        while vector_batch := list(islice(embeddings, batch_size)):
            vectors = np.asarray(vector_batch, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] == 0:
                raise ValueError("Embedding output must be a non-empty 2D array.")
            if processed + vectors.shape[0] > len(chunks):
                raise ValueError("Embedding output contains too many vectors.")
            if not np.isfinite(vectors).all():
                raise ValueError("Embedding output contains non-finite values.")

            if index is None:
                index = faiss.IndexFlatIP(vectors.shape[1])
            elif vectors.shape[1] != index.d:
                raise ValueError("Embedding dimensions changed between batches.")

            faiss.normalize_L2(vectors)
            index.add(vectors)
            processed += vectors.shape[0]
            progress.update(vectors.shape[0])

    if processed != len(chunks) or index is None:
        raise ValueError(f"Expected {len(chunks)} embeddings, received {processed}.")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_index = index_path.with_name(f"{index_path.name}.tmp")
    temporary_manifest = manifest_path.with_name(f"{manifest_path.name}.tmp")
    faiss.write_index(index, str(temporary_index))
    manifest = {
        "format_version": INDEX_FORMAT_VERSION,
        "model_name": model_name,
        "dimension": int(index.d),
        "count": len(chunks),
        "chunk_ids": ids,
        "corpus_sha256": corpus_fingerprint(chunks),
        "index_sha256": _file_sha256(temporary_index),
    }
    with temporary_manifest.open("w", encoding="utf-8") as destination:
        json.dump(manifest, destination, ensure_ascii=False, indent=2)
        destination.write("\n")

    temporary_index.replace(index_path)
    temporary_manifest.replace(manifest_path)
    return len(chunks), int(index.d)


def load_faiss_index(
    chunks: list[dict[str, Any]],
    index_path: Path,
    manifest_path: Path,
    model_name: str,
):
    chunks = indexable_chunks(chunks)
    if not index_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dense index is missing ({index_path}). Build it with "
            "`python scripts/build_chunk_index.py`."
        )

    with manifest_path.open(encoding="utf-8") as source:
        manifest = json.load(source)

    ids = _chunk_ids(chunks)
    if manifest.get("format_version") != INDEX_FORMAT_VERSION:
        raise ValueError("Unsupported FAISS index manifest format.")
    if manifest.get("model_name") != model_name:
        raise ValueError(
            "The FAISS index uses a different embedding model; rebuild the index."
        )
    if manifest.get("chunk_ids") != ids or manifest.get("count") != len(chunks):
        raise ValueError(
            "FAISS chunk order differs from the corpus; rebuild the index."
        )
    if manifest.get("corpus_sha256") != corpus_fingerprint(chunks):
        raise ValueError("The chunk corpus changed; rebuild the FAISS index.")
    if manifest.get("index_sha256") != _file_sha256(index_path):
        raise ValueError("FAISS index and manifest do not match; rebuild the index.")

    index = faiss.read_index(str(index_path))
    if (
        index.ntotal != len(chunks)
        or index.d != manifest.get("dimension")
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
    ):
        raise ValueError("FAISS index metadata is invalid; rebuild the index.")
    return index
