"""Retriever: rank passages by similarity to queries.

Returns top num_passages for the first query in a (single-query typical usage).
"""

import Levenshtein
from scipy.spatial.distance import cosine
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from memory_1.retrieval.colbert import colbert_reranker
from memory_1.retrieval.embeddings import get_bert_embeddings
from memory_1.retrieval.preprocess import text_cleaning


def retriever(
    a: list[str],
    b: list[str],
    similarity_algorithm: str = "levenshtein",
    num_passages: int = 10,
    debug: bool = False,
) -> list[str]:
    """Retrieve top num_passages from b most similar to each query in a.

    similarity_algorithm: levenshtein | tfidf | bert_cosine | colbert_reranker
    Returns: list of retrieved passages (raw text) for the first query in a.
    """
    b = [para for text in b for para in text.split("\n")]
    b = [para for para in b if para]
    a_raw = list(a)
    b_raw = list(b)

    if debug:
        print(f"There are {len(b)} paragraphs in the kaggle data")

    a_cleaned = [text_cleaning(aa) for aa in a]
    b_cleaned = [text_cleaning(bb) for bb in b]

    vectorizer = None
    if similarity_algorithm in ("all", "tfidf"):
        vectorizer = TfidfVectorizer(
            stop_words="english",
            min_df=2,
            norm="l2",
        )
        vectorizer.fit_transform(b_cleaned)
        vectorizer.get_feature_names_out()

    similarities = []
    retrieved_passages = []

    for i, aa in enumerate(a_cleaned):
        if i > 0:
            break
        if similarity_algorithm in ("all", "tfidf"):
            a_vec = vectorizer.transform([aa])

        for j, bb in tqdm(enumerate(b_cleaned), total=len(b_cleaned), disable=not debug):
            if not aa or not bb:
                continue

            if debug:
                print("-----------------------------------------------------------------------")
                print(f"Comparing: '{aa[:100]}' and '{bb[:100]}'")

            if similarity_algorithm in ("all", "levenshtein"):
                sim = (1 - Levenshtein.distance(aa, bb) / max(len(aa), len(bb), 1)) * 100
                similarities.append([i, j, sim, "levenshtein"])

            if similarity_algorithm in ("all", "tfidf"):
                b_vec = vectorizer.transform([bb])
                if a_vec.toarray()[0].sum() > 0 and b_vec.toarray()[0].sum() > 0:
                    sim = (1 - cosine(a_vec.toarray()[0], b_vec.toarray()[0])) * 100
                else:
                    sim = 0.0
                similarities.append([i, j, sim, "tfidf"])

            if similarity_algorithm in ("all", "bert_cosine"):
                emb_a = get_bert_embeddings(aa)
                emb_b = get_bert_embeddings(bb)
                emb_a_np = emb_a.cpu().numpy() if hasattr(emb_a, "cpu") else emb_a
                emb_b_np = emb_b.cpu().numpy() if hasattr(emb_b, "cpu") else emb_b
                if emb_a_np.ndim > 1:
                    emb_a_np = emb_a_np.mean(axis=0)
                if emb_b_np.ndim > 1:
                    emb_b_np = emb_b_np.mean(axis=0)
                sim = (1 - cosine(emb_a_np, emb_b_np)) * 100
                similarities.append([i, j, sim, "bert_cosine"])

            if similarity_algorithm in ("all", "colbert_reranker"):
                emb_a = get_bert_embeddings(aa)
                emb_b = get_bert_embeddings(bb)
                emb_a_list = [
                    emb_a[k].cpu().numpy() if hasattr(emb_a[k], "cpu") else emb_a[k]
                    for k in range(emb_a.shape[0])
                ]
                emb_b_list = [
                    emb_b[k].cpu().numpy() if hasattr(emb_b[k], "cpu") else emb_b[k]
                    for k in range(emb_b.shape[0])
                ]
                colbert_sims = colbert_reranker([emb_a_list], [emb_b_list])
                similarities.append([i, j, colbert_sims[0][2], "colbert_reranker"])

        sims_for_query = [s for s in similarities if s[0] == i]
        if similarity_algorithm != "all":
            sims_for_query = [s for s in sims_for_query if s[3] == similarity_algorithm]
        if similarity_algorithm == "colbert_reranker":
            sims_for_query = sorted(sims_for_query, key=lambda x: x[2], reverse=False)
        else:
            sims_for_query = sorted(sims_for_query, key=lambda x: x[2], reverse=True)

        for k in range(min(num_passages, len(sims_for_query))):
            idx = sims_for_query[k][1]
            retrieved_passages.append(b_raw[idx])
            if debug:
                print(f"Similarity: {similarities[k][2]}")
                print(f"Text B: {b_cleaned[idx][:100]}")

    if debug:
        print(f"Retrieved passages for Q: {a_raw[0][:50]}...")
        for idx, rp in enumerate(retrieved_passages):
            print(f"{idx + 1}. {rp[:100]}...")

    return retrieved_passages
