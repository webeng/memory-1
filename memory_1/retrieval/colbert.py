"""ColBERT re-ranker for token-level similarity."""

import numpy as np
from scipy.spatial.distance import cosine


def colbert_reranker(a: list, b: list) -> list[tuple[int, int, float]]:
    """Rank query-document pairs by ColBERT-style max-sim aggregation.

    a: list of query token embeddings (each element is iterable of token vectors)
    b: list of document token embeddings (each element is iterable of token vectors)
    Returns: sorted list of [query_idx, doc_idx, score] (lower score = higher similarity)
    """
    similarities = []

    for query_idx, aa in enumerate(a):
        for doc_idx, bb in enumerate(b):
            query_document_score = 0.0

            for aaa in aa:
                max_sim = float("inf")
                aaa_arr = np.asarray(aaa)
                for bbb in bb:
                    bbb_arr = np.asarray(bbb)
                    distance = cosine(aaa_arr, bbb_arr) * 100
                    if distance < max_sim:
                        max_sim = distance
                query_document_score += max_sim

            similarities.append([query_idx, doc_idx, query_document_score])

    similarities.sort(key=lambda x: x[2], reverse=False)
    return similarities
