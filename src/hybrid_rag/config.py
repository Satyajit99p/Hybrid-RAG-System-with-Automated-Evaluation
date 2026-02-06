from __future__ import annotations

import os
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

_env_data_dir = os.getenv("RAG_DATA_DIR")
if _env_data_dir:
    DATA_DIR = Path(_env_data_dir).expanduser().resolve()
elif (ROOT_DIR / "data").exists():
    DATA_DIR = ROOT_DIR / "data"
else:
    DATA_DIR = ROOT_DIR

CORPUS_PATH = DATA_DIR / "corpus_chunks.jsonl"
QUERIES_PATH = DATA_DIR / "wiki_qa_100.json"

MODEL_NAME = "all-MiniLM-L6-v2"  # fast & good
# MODEL_NAME = "all-mpnet-base-v2"  # higher quality, slower

TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9]+\b")
