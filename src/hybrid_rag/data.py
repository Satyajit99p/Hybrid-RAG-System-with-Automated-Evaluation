from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any


def load_chunks(jsonl_path: Path) -> List[Dict[str, Any]]:
    """
    Loads document chunks from a JSONL file.

    Args:
        jsonl_path (Path): The path to the JSONL file.

    Returns:
        list: A list of dictionaries, where each dictionary represents a chunk.
    """
    records: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records
