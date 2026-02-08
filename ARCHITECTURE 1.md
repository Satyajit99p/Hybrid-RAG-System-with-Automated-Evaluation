# Hybrid RAG System — Architecture Diagram

This document describes the architecture of the **Hybrid Retrieval-Augmented Generation (RAG)** system that combines dense vector retrieval, sparse keyword retrieval (BM25), and Reciprocal Rank Fusion (RRF) to answer questions over a Wikipedia corpus of 500 articles, with an automated evaluation framework over 100 generated questions.

**Alignment with this solution:** All diagrams and tables below are validated against the codebase. The **Data pipeline** (Section 2) and **Evaluation architecture** (Section 7) reflect the problem specification; the repo uses a pre-built `corpus_chunks.jsonl` and `wiki_qa_100.json` (config: `QUERIES_PATH`). RAG retrieval and generation flow match `hybrid_retrieve` → `build_context` / `build_prompt` / `generate_flan_t5` in code.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph INPUT[" "]
        UserQuery["User Query"]
        QADataset["100 Q&A Dataset (Evaluation)"]
    end

    subgraph DATA_LAYER["Data Layer"]
        FixedURLs["fixed_urls.json\n(200 URLs)"]
        RandomURLs["random_urls.json\n(300 URLs per run)"]
        Corpus["corpus_chunks.jsonl\n(Chunked text + metadata)"]
    end

    subgraph RETRIEVAL["Hybrid Retrieval"]
        Dense["Dense Vector Retrieval\n(Sentence Embeddings + FAISS)"]
        Sparse["Sparse Keyword Retrieval\n(BM25)"]
        RRF["Reciprocal Rank Fusion\n(RRF, k=60)"]
        TopN["Top-N Chunks\n(final context)"]
    end

    subgraph GENERATION["Generation"]
        Context["Build Context\n(max tokens)"]
        Prompt["Build Prompt\n(query + context)"]
        LLM["LLM (Flan-T5-base)"]
        Answer["Generated Answer"]
    end

    subgraph UI["User Interface"]
        Streamlit["Streamlit App"]
    end

    subgraph EVAL["Automated Evaluation"]
        EvalPipeline["Evaluation Pipeline"]
        MRR["MRR (URL-level)"]
        CustomMetrics["Custom Metrics"]
        Report["Report (PDF/HTML)"]
    end

    UserQuery --> Streamlit
    Streamlit --> RETRIEVAL
    Corpus --> Dense
    Corpus --> Sparse
    UserQuery --> Dense
    UserQuery --> Sparse
    Dense --> RRF
    Sparse --> RRF
    RRF --> TopN
    TopN --> Context
    UserQuery --> Prompt
    Context --> Prompt
    Prompt --> LLM
    LLM --> Answer
    Answer --> Streamlit
    FixedURLs --> Corpus
    RandomURLs --> Corpus

    QADataset --> EvalPipeline
    EvalPipeline --> RETRIEVAL
    EvalPipeline --> MRR
    EvalPipeline --> CustomMetrics
    MRR --> Report
    CustomMetrics --> Report
```

---

## 2. Data Pipeline (Corpus Construction)

```mermaid
flowchart LR
    subgraph URL_Collection["URL Collection"]
        Fixed["200 Fixed URLs\n(fixed_urls.json)\nUnique per group"]
        Random["300 Random URLs\n(random_urls.json)\nResampled per indexing run"]
    end

    subgraph Preprocess["Preprocessing"]
        Fetch["Fetch & Extract\nWikipedia pages"]
        Filter["Filter: min 200 words"]
        Clean["Clean text"]
        Chunk["Chunk: 200–400 tokens\n50-token overlap"]
    end

    subgraph Storage["Storage"]
        JSONL["corpus_chunks.jsonl\nchunk_id, url, title,\nchunk_index, text, source_type"]
    end

    Fixed --> Fetch
    Random --> Fetch
    Fetch --> Filter
    Filter --> Clean
    Clean --> Chunk
    Chunk --> JSONL
```

**Corpus schema (per chunk):** `chunk_id`, `url`, `title`, `chunk_index`, `source_type` (fixed/random), `text`.

*In this repo:* Corpus is consumed from pre-built `corpus_chunks.jsonl` via `load_chunks()` in `data.py`. The diagram above describes how the corpus is produced per specification (fetch → filter → clean → chunk); build scripts may live outside this package.

---

## 3. Hybrid Retrieval Pipeline (Query-Time)

```mermaid
flowchart TB
    Query["Query"]

    subgraph Dense["Dense Retrieval"]
        EmbModel["Sentence Transformer\n(all-MiniLM-L6-v2)"]
        FAISS["FAISS Index\n(cosine similarity)"]
        DenseTopK["Top-K dense results\n(dense_score)"]
    end

    subgraph Sparse["Sparse Retrieval"]
        Tokenize["Tokenize query & corpus"]
        BM25["BM25 scoring\n(k1=1.5, b=0.75)"]
        SparseTopK["Top-K BM25 results\n(bm25_score)"]
    end

    subgraph Fusion["RRF Fusion"]
        RRF["RRF_score(d) = Σ 1/(k+rank+1)\nrank 0-based, k=60"]
        Sort["Sort by RRF score"]
        Final["Top-N chunks\n(final_k)"]
    end

    Query --> EmbModel
    Query --> Tokenize
    Corpus["Corpus Chunks"] --> FAISS
    Corpus --> BM25
    EmbModel --> FAISS
    FAISS --> DenseTopK
    Tokenize --> BM25
    BM25 --> SparseTopK
    DenseTopK --> RRF
    SparseTopK --> RRF
    RRF --> Sort
    Sort --> Final
```

**Parameters (as in code):** `dense_k=20`, `sparse_k=20` (`hybrid.py` and app default), `rrf_k=60` (fixed in app; default in `rrf_fusion`), `final_k=8` (default in `hybrid_retrieve`; Streamlit slider default is 6). BM25 uses `k1=1.5`, `b=0.75`.

---

## 4. Generation Pipeline

```mermaid
flowchart LR
    TopChunks["Top-N chunks\n(from RRF)"]
    Query["User query"]

    subgraph Gen["Generation"]
        BuildCtx["build_context()\nConcatenate chunks\nup to max_tokens"]
        BuildPrompt["build_prompt()\nSystem + Context + Question"]
        FlanT5["Flan-T5-base\n(seq2seq)"]
        Decode["Decode answer"]
    end

    TopChunks --> BuildCtx
    BuildCtx --> BuildPrompt
    Query --> BuildPrompt
    BuildPrompt --> FlanT5
    FlanT5 --> Decode
    Decode --> Answer["Generated Answer"]
```

**Context:** `build_context()` concatenates chunk texts until a word budget is reached (parameter `max_tokens`; app and `rag_answer()` use 1000). **Prompt:** Instruction + context + question; Flan-T5 generates answer only (`max_new_tokens=256`, `max_length=2048` for input).

---

## 5. End-to-End RAG Request Flow

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit UI
    participant H as hybrid_retrieve()
    participant D as Dense (FAISS)
    participant B as BM25
    participant R as RRF
    participant G as Flan-T5

    U->>S: Enter query
    S->>H: hybrid_retrieve(query)
    H->>D: dense_search(query, k=20)
    H->>B: bm25_search(query, k=20)
    D-->>H: dense results
    B-->>H: sparse results
    H->>R: rrf_fusion([dense, sparse], k=60)
    R-->>H: fused top-N
    H-->>S: top-N chunks (with rrf_score, dense_score, bm25_score)
    S->>G: build_context → build_prompt → generate_flan_t5()
    G-->>S: answer
    S->>U: Answer + chunks + scores + response time
```

---

## 6. Codebase Mapping

| Component | Module / File |
|-----------|----------------|
| Config & paths | `src/hybrid_rag/config.py` |
| Load chunks | `src/hybrid_rag/data.py` → `load_chunks()` |
| Dense retrieval | `src/hybrid_rag/retrieval/dense.py` → `dense_search()`, FAISS, SentenceTransformer |
| BM25 retrieval | `src/hybrid_rag/retrieval/bm25.py` → `bm25_search()`, `tokenize()`, `get_document_properties()` |
| RRF fusion | `src/hybrid_rag/retrieval/rrf.py` → `rrf_fusion()` |
| Hybrid orchestrator | `src/hybrid_rag/retrieval/hybrid.py` → `hybrid_retrieve()` |
| Context & prompt | `src/hybrid_rag/generation/flan_t5.py` → `build_context()`, `build_prompt()` |
| Answer generation | `src/hybrid_rag/generation/flan_t5.py` → `generate_flan_t5()`, `rag_answer()` |
| Streamlit UI | `app.py` — query input, Run RAG, answer, response time, expandable chunks (chunk_id, url, chunk_index, rrf_score, dense_score, bm25_score, text). Sidebar: Dense top-K, BM25 top-K, Final context chunks (RRF). |

---

## 7. Evaluation Architecture (Problem Specification)

```mermaid
flowchart TB
    subgraph QGen["Question Generation"]
        CorpusEval["Corpus / Chunks"]
        LLM_Gen["LLM / Extraction"]
        QA_100["100 Q&A pairs\n(JSON/CSV)\nquestion_types, source_id, ground_truth"]
    end

    subgraph EvalPipeline["Evaluation Pipeline"]
        LoadQA["Load 100 questions"]
        RAGRun["Run RAG per question"]
        Metrics["Compute metrics"]
        ReportGen["Generate report"]
    end

    subgraph MetricsDetail["Metrics"]
        MRR["MRR (URL-level)\n1/rank of first correct URL"]
        Custom1["Custom metric 1\n(e.g. F1, BERTScore)"]
        Custom2["Custom metric 2\n(e.g. Precision@K)"]
    end

    subgraph Outputs["Outputs"]
        CSV["Results CSV/JSON"]
        PDF["Report PDF"]
        HTML["Report HTML"]
    end

    CorpusEval --> LLM_Gen
    LLM_Gen --> QA_100
    QA_100 --> LoadQA
    LoadQA --> RAGRun
    RAGRun --> Metrics
    Metrics --> MRR
    Metrics --> Custom1
    Metrics --> Custom2
    MRR --> ReportGen
    Custom1 --> ReportGen
    Custom2 --> ReportGen
    ReportGen --> CSV
    ReportGen --> PDF
    ReportGen --> HTML
```

**Mandatory:** MRR at URL level (rank of first correct Wikipedia URL in retrieved results). **Additional:** Two custom metrics (e.g. answer quality, retrieval quality, faithfulness) with justification, formula, and interpretation. **Innovative:** e.g. adversarial tests, ablation (dense-only vs sparse-only vs hybrid), error analysis, LLM-as-judge, dashboard.

*In this repo:* `config.py` defines `QUERIES_PATH` for `wiki_qa_100.json` (100 Q&A pairs with `id`, `question`, `answer`, `question_type`, `category`, `source_id`, `difficulty`). The evaluation pipeline (load questions → run RAG → compute MRR and custom metrics → generate report) is specified above; implementation may be in separate evaluation scripts or run manually.

---

## 8. Deployment & Artifacts

| Artifact | Description |
|----------|-------------|
| `fixed_urls.json` | 200 fixed Wikipedia URLs (constant across runs) |
| `random_urls.json` | 300 random Wikipedia URLs (resampled per indexing) |
| `corpus_chunks.jsonl` | Preprocessed chunk corpus |
| Vector index | In-memory FAISS index (built from corpus + embeddings at runtime) |
| BM25 structures | In-memory (inverted index, doc lengths, etc.) from corpus |
| `wiki_qa_100.json` | 100-question evaluation set (ids, question, answer, type, source_id) |
| Streamlit app | `streamlit run app.py` (local or hosted) |

---

## 9. Technology Stack Summary

| Layer | Technology |
|-------|------------|
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector index | FAISS (IndexFlatIP, cosine via normalized embeddings) |
| Sparse retrieval | BM25 (custom implementation) |
| Fusion | RRF (k=60) |
| LLM | Hugging Face Transformers (`google/flan-t5-base`) |
| UI | Streamlit |
| Data | JSON (URLs), JSONL (corpus), JSON (Q&A dataset) |

This architecture supports the full specification: 500-URL corpus (200 fixed + 300 random), hybrid retrieval (dense + BM25 + RRF), Flan-T5 generation, Streamlit UI with scores and timing, and an evaluation framework centered on MRR and custom metrics with report generation.
