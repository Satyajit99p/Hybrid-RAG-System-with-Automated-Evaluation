from pathlib import Path
import sys
import time

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hybrid_rag.retrieval.hybrid import hybrid_retrieve
from hybrid_rag.generation.flan_t5 import build_context, build_prompt, generate_flan_t5

# -------------------------
# Page setup
# -------------------------
st.set_page_config(
    page_title="Hybrid RAG Demo",
    layout="wide"
)

st.title("🔎 Hybrid RAG System (BM25 + Dense + RRF)")

st.markdown(
    """
    - **Sparse**: BM25
    - **Dense**: Sentence Embeddings
    - **Fusion**: Reciprocal Rank Fusion (RRF)
    - **Generator**: Flan-T5-base
    """
)

# -------------------------
# Sidebar controls
# -------------------------
st.sidebar.header("Retrieval Settings")

dense_k = st.sidebar.slider("Dense top-K", 5, 50, 20)
sparse_k = st.sidebar.slider("BM25 top-K", 5, 50, 20)
final_k = st.sidebar.slider("Final context chunks (RRF)", 3, 15, 6)

# -------------------------
# Query input
# -------------------------
query = st.text_input(
    "Enter your question",
    placeholder="What is reinforcement learning?"
)

run = st.button("Run RAG")

# -------------------------
# Run pipeline
# -------------------------
if run and query.strip():
    start_time = time.time()

    # --- Retrieval ---
    fused_results = hybrid_retrieve(
        query,
        dense_k=dense_k,
        sparse_k=sparse_k,
        final_k=final_k,
        rrf_k=60,
    )

    # --- Generation ---
    context = build_context(fused_results, max_tokens=1000)
    prompt = build_prompt(query, context)
    answer = generate_flan_t5(prompt)

    total_time = time.time() - start_time

    # -------------------------
    # Answer
    # -------------------------
    st.subheader("🧠 Generated Answer")
    st.write(answer)

    st.caption(f"⏱️ Response time: **{total_time:.2f} seconds**")

    # -------------------------
    # Retrieved chunks
    # -------------------------
    st.subheader("📄 Retrieved Context Chunks")

    for i, r in enumerate(fused_results, 1):
        with st.expander(f"Chunk {i} | {r['chunk_id']}"):
            st.markdown(f"**Source URL:** {r['url']}")
            st.markdown(f"**Chunk index:** {r['chunk_index']}")
            st.markdown(f"**RRF score:** `{r['rrf_score']:.4f}`")

            # Optional: show dense / sparse score if present
            if "dense_score" in r:
                st.markdown(f"**Dense score:** `{r['dense_score']:.4f}`")
            if "bm25_score" in r:
                st.markdown(f"**BM25 score:** `{r['bm25_score']:.4f}`")

            st.markdown("---")
            st.write(r["text"])

else:
    st.info("Enter a question and click **Run RAG**.")
