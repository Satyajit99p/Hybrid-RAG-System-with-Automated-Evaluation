from __future__ import annotations

from typing import List, Dict, Any

from .dense import dense_search
from .bm25 import bm25_search
from .rrf import rrf_fusion


def hybrid_retrieve(
    query: str,
    dense_k: int = 20,
    sparse_k: int = 20,
    final_k: int = 8,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Performs a hybrid retrieval combining dense (FAISS) and sparse (BM25) search,
    then fuses the results using Reciprocal Rank Fusion (RRF).

    Args:
        query (str): The search query string.
        dense_k (int, optional): The number of results to retrieve from the dense search. Defaults to 20.
        sparse_k (int, optional): The number of results to retrieve from the sparse search. Defaults to 20.
        final_k (int, optional): The number of top fused results to return. Defaults to 8.
        rrf_k (int, optional): The RRF constant. Defaults to 60.

    Returns:
        list: A list of dictionaries, representing the top 'final_k' fused results,
              each including an 'rrf_score'.
    """
    dense_results = dense_search(query, k=dense_k)
    sparse_results = bm25_search(query, k=sparse_k)

    fused = rrf_fusion([dense_results, sparse_results], k=rrf_k)
    return fused[:final_k]
