# Model Configuration, Hardware, and Training Details

## Model Configuration

### Dense Retrieval Model

- Model: all-MiniLM-L6-v2 (SentenceTransformers)
- Source: Hugging Face model hub
- Usage: Embedding generation for dense retrieval
- Embedding normalization: Enabled
- Batch size: 32
- Vector index: FAISS IndexFlatIP (inner product)

### Generator Model

- Model: google/flan-t5-base (Transformers)
- Source: Hugging Face model hub
- Usage: Sequence-to-sequence generation for answers
- Prompting: Context + question with instruction to answer from context only
- Max input length: 2048 tokens (tokenizer truncation)
- Max new tokens: 256 (generation)
- Decoding: Greedy (do_sample = false)

### Retrieval Configuration (Hybrid RAG)

- Hybrid retrieval: BM25 + dense retrieval + RRF fusion
- Default candidate sizes:
  - Dense top-k: 20
  - Sparse (BM25) top-k: 20
  - Final fused top-k: 6
- Context construction: Up to ~1000 whitespace tokens from retrieved chunks

### Data Configuration

- Corpus: corpus_chunks.jsonl
- Queries: wiki_qa_100.json
- Data directory: Repo root by default; override with RAG_DATA_DIR

## Hardware

- CPU-only dependencies are declared (faiss-cpu).
- The code does not explicitly move models to GPU.
- Hardware requirements are therefore not fixed in code; runtime will use the default device provided by PyTorch and the environment.

## Training and Fine-Tuning

- No training or fine-tuning is performed in this repository.
- Both models are used as pre-trained checkpoints downloaded at runtime:
  - all-MiniLM-L6-v2 for dense embeddings
  - google/flan-t5-base for generation

## Notes and Limitations

- Exact model versions are not pinned in the code; they are resolved by the Hugging Face hub at download time.
- If you require reproducibility, pin specific model revisions and package versions.