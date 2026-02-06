from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hybrid_rag.retrieval.bm25 import bm25_search
from hybrid_rag.retrieval.dense import dense_search
from hybrid_rag.retrieval.hybrid import hybrid_retrieve
from hybrid_rag.generation.flan_t5 import build_context, build_prompt, generate_flan_t5


def main() -> None:
    query = "What is reinforcement learning?"

    print("=== BM25 ===")
    bm25_results = bm25_search(query, k=3)
    for i, r in enumerate(bm25_results, 1):
        print(f"{i}. {r['chunk_id']} | score={r['bm25_score']:.4f}")

    print("\n=== Dense ===")
    dense_results = dense_search(query, k=3)
    for i, r in enumerate(dense_results, 1):
        print(f"{i}. {r['chunk_id']} | score={r['dense_score']:.4f}")

    print("\n=== Hybrid (RRF) ===")
    hybrid_results = hybrid_retrieve(query, dense_k=5, sparse_k=5, final_k=3)
    for i, r in enumerate(hybrid_results, 1):
        print(f"{i}. {r['chunk_id']} | rrf={r['rrf_score']:.4f}")

    print("\n=== Flan-T5 Answer ===")
    context = build_context(hybrid_results, max_tokens=400)
    prompt = build_prompt(query, context)
    answer = generate_flan_t5(prompt, max_new_tokens=128)
    print(answer)


if __name__ == "__main__":
    main()
