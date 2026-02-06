# Hybrid RAG System with Automated Evaluation

Hybrid Retrieval-Augmented Generation (RAG) demo using BM25 + Dense retrieval + RRF fusion and Flan-T5 for answer generation, served via Streamlit.

## Project Structure

- app.py: Streamlit UI
- src/hybrid_rag: Core package
  - retrieval: BM25, dense (FAISS), hybrid, RRF
  - generation: Flan-T5 prompt + generation
- data files: corpus_chunks.jsonl, wiki_qa_100.json
- test_run.py: CLI test script for BM25, dense, hybrid, and Flan-T5

## Setup (Windows PowerShell)

1) Create/activate venv:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies:

```
pip install -r requirements.txt
```

## Run Streamlit App

```
streamlit run app.py
```

## Run Test Script

```
python test_run.py
```

## Notes

- Data paths are resolved from the repo root by default.
- Optionally set RAG_DATA_DIR to point to a different data folder.
