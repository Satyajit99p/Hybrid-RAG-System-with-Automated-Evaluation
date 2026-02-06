from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Dict, Any, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import CORPUS_PATH, MODEL_NAME
from ..data import load_chunks


@lru_cache(maxsize=1)
def _load_records(corpus_path: str) -> List[Dict[str, Any]]:
    return load_chunks(Path(corpus_path))


@lru_cache(maxsize=1)
def _get_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def _generate_embeddings(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return np.array(embeddings).astype("float32")


def _build_vector_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


@lru_cache(maxsize=1)
def _get_dense_resources(corpus_path: str, model_name: str) -> Tuple[List[Dict[str, Any]], SentenceTransformer, faiss.IndexFlatIP]:
    records = _load_records(corpus_path)
    texts = [r["text"] for r in records]

    model = _get_embedding_model(model_name)
    embeddings = _generate_embeddings(model, texts)
    index = _build_vector_index(embeddings)

    return records, model, index


def dense_search(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Performs a dense vector search using a SentenceTransformer model and FAISS index.

    Args:
        query (str): The search query string.
        k (int, optional): The number of top results to return. Defaults to 5.

    Returns:
        list: A list of dictionaries, each containing score, chunk_id, url, chunk_index, and text.
    """
    records, model, index = _get_dense_resources(str(CORPUS_PATH), MODEL_NAME)

    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, k)

    results: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        r = records[int(idx)]
        results.append(
            {
                "chunk_id": r["chunk_id"],
                "url": r["url"],
                "chunk_index": r["chunk_index"],
                "text": r["text"],
                "dense_score": float(score),
            }
        )

    return results
