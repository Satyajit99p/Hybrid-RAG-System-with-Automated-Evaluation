from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple, Any

from ..config import CORPUS_PATH, TOKEN_PATTERN
from ..data import load_chunks


def tokenize(text: str) -> List[str]:
    """
    Tokenizes a given text into alphanumeric tokens.

    Args:
        text (str): The input text string.

    Returns:
        list: A list of lowercase alphanumeric tokens.
    """
    return TOKEN_PATTERN.findall(text.lower())


@lru_cache(maxsize=1)
def get_document_properties(corpus_path: str = str(CORPUS_PATH)) -> Tuple[
    List[Dict[str, Any]],
    List[str],
    Dict[str, int],
    List[Counter],
    List[int],
    Dict[str, List[int]],
    float,
    int,
]:
    """
    Processes the corpus to extract document properties required for BM25.

    Args:
        corpus_path (str, optional): The path to the JSONL corpus file. Defaults to CORPUS_PATH.

    Returns:
        tuple: A tuple containing:
            - records (list): Original list of document records.
            - documents (list): List of text content from each document.
            - doc_freq (defaultdict): Dictionary mapping terms to their document frequencies.
            - term_freqs (list): List of Counter objects, where each Counter stores term frequencies for a document.
            - doc_lengths (list): List of document lengths (in terms).
            - inverted_index (defaultdict): Dictionary mapping terms to a list of document IDs they appear in.
            - avg_doc_len (float): The average document length across the corpus.
            - total_chunks (int): The total number of documents/chunks in the corpus.
    """
    corpus_path_obj = Path(corpus_path)
    records = load_chunks(corpus_path_obj)
    documents = [r["text"] for r in records]
    total_chunks = len(documents)

    doc_freq: Dict[str, int] = defaultdict(int)
    term_freqs: List[Counter] = []
    doc_lengths: List[int] = []
    inverted_index: Dict[str, List[int]] = defaultdict(list)

    for doc_id, text in enumerate(documents):
        tokens = tokenize(text)
        tf = Counter(tokens)

        term_freqs.append(tf)
        doc_lengths.append(len(tokens))

        for term in tf:
            doc_freq[term] += 1
            inverted_index[term].append(doc_id)

    avg_doc_len = sum(doc_lengths) / total_chunks if total_chunks else 0.0

    return (
        records,
        documents,
        doc_freq,
        term_freqs,
        doc_lengths,
        inverted_index,
        avg_doc_len,
        total_chunks,
    )


def bm25_idf(doc_freq: Dict[str, int], term: str, total_chunks: int) -> float:
    """
    Calculates the BM25 Inverse Document Frequency (IDF) for a given term.

    Args:
        doc_freq (dict): A dictionary containing document frequencies for terms.
        term (str): The term for which to calculate the IDF.
        total_chunks (int): The total number of documents/chunks in the corpus.

    Returns:
        float: The BM25 IDF value for the term.
    """
    df = doc_freq.get(term, 0)
    return math.log(1 + (total_chunks - df + 0.5) / (df + 0.5)) if total_chunks else 0.0


def bm25_search(query: str, k: int = 5, k1: float = 1.5, b: float = 0.75) -> List[Dict[str, Any]]:
    """
    Performs a BM25 sparse keyword search on the corpus.

    Args:
        query (str): The search query string.
        k (int, optional): The number of top results to return. Defaults to 5.
        k1 (float, optional): BM25 parameter for term frequency saturation. Defaults to 1.5.
        b (float, optional): BM25 parameter for document length normalization. Defaults to 0.75.

    Returns:
        list: A list of dictionaries, each containing score, chunk_id, url, chunk_index, and text.
    """
    (
        records,
        _documents,
        doc_freq,
        term_freqs,
        doc_lengths,
        inverted_index,
        avg_doc_len,
        total_chunks,
    ) = get_document_properties(str(CORPUS_PATH))

    query_terms = tokenize(query)
    scores: Dict[int, float] = defaultdict(float)

    for term in query_terms:
        if term not in inverted_index:
            continue

        idf = bm25_idf(doc_freq, term, total_chunks)

        for doc_id in inverted_index[term]:
            tf = term_freqs[doc_id][term]
            dl = doc_lengths[doc_id]

            denom = tf + k1 * (1 - b + b * dl / avg_doc_len) if avg_doc_len else 1.0
            score = idf * (tf * (k1 + 1)) / denom
            scores[doc_id] += score

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]

    results: List[Dict[str, Any]] = []
    for doc_id, score in ranked:
        r = records[doc_id]
        results.append(
            {
                "chunk_id": r["chunk_id"],
                "url": r["url"],
                "chunk_index": r["chunk_index"],
                "text": r["text"],
                "bm25_score": score,
            }
        )

    return results
