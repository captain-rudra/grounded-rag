"""
Stage 2 — Retrieval
Embed the user query and find the top-k most similar chunks in the FAISS index.

FAISS similarity_search_with_score returns L2 distances when the index was built
with raw embeddings, or inner-product scores when embeddings are normalised (which
we do in ingestion.py).  Either way, lower score = less similar for L2,
higher = more similar for inner-product.  We surface both the text and the score
so the UI can display them if desired.
"""

from typing import List, Tuple

from langchain_community.vectorstores import FAISS


def retrieve_chunks(
    vector_store: FAISS,
    query: str,
    k: int = 4,
) -> List[Tuple[str, float]]:
    """
    Retrieve the top-k chunks most semantically similar to `query`.

    Parameters
    ----------
    vector_store : FAISS
        The populated index returned by `ingest_pdf`.
    query : str
        The user's question.
    k : int
        Number of chunks to retrieve (default 4 — enough context without
        overloading the LLM prompt).

    Returns
    -------
    List of (chunk_text, similarity_score) tuples, ordered most-similar first.
    """
    if not query.strip():
        raise ValueError("Query must not be empty.")

    results = vector_store.similarity_search_with_score(query, k=k)

    # Each result is (Document, float).  We unwrap to plain strings + scores.
    return [(doc.page_content, float(score)) for doc, score in results]
