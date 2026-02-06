from __future__ import annotations

from typing import Dict, List, Any


def rrf_fusion(results_lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
    """
    Combines multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Args:
        results_lists (list): A list of ranked lists, where each inner list contains result dicts.
        k (int): RRF constant to dampen the impact of rank. Defaults to 60.

    Returns:
        list: A list of fused result dicts sorted by descending rrf_score.
    """
    fused: Dict[str, Dict[str, Any]] = {}

    for results in results_lists:
        for rank, r in enumerate(results):
            key = r.get("chunk_id") or f"{r.get('url')}::{r.get('chunk_index')}"

            if key not in fused:
                fused[key] = {**r, "rrf_score": 0.0}

            fused[key]["rrf_score"] += 1.0 / (k + rank + 1)

            if "dense_score" in r:
                fused[key]["dense_score"] = r["dense_score"]
            if "bm25_score" in r:
                fused[key]["bm25_score"] = r["bm25_score"]

    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
