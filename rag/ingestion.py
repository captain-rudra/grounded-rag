"""
Stage 1 — Ingestion
PDF bytes → raw text → overlapping chunks → sentence-transformer embeddings → FAISS index.

Design notes:
- RecursiveCharacterTextSplitter with chunk_size=2000 chars ≈ 500 tokens (English avg 4 chars/token).
- Overlap of 200 chars ≈ 50 tokens keeps cross-boundary context intact.
- Embeddings run locally via sentence-transformers; no API key required.
- FAISS index is in-memory only — no disk I/O, safe for HF Spaces.
"""

import io
from typing import List, Tuple

import pypdf
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Parse a PDF from raw bytes and extract all page text.
    Raises ValueError for image-only (scanned) PDFs that yield no text.
    """
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            pages.append(text.strip())

    if not pages:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned/image-only document. "
            "Please use a text-based PDF."
        )
    return "\n\n".join(pages)


def chunk_text(text: str) -> List[str]:
    """
    Split document text into overlapping chunks suitable for embedding.

    RecursiveCharacterTextSplitter tries paragraph → sentence → word boundaries
    in order, so chunks stay semantically coherent.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,       # ≈ 500 tokens for English text
        chunk_overlap=200,     # ≈ 50-token overlap to preserve cross-boundary context
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if c.strip()]


def get_embeddings_model() -> HuggingFaceEmbeddings:
    """
    Load the sentence-transformer model used for both document and query embedding.

    all-MiniLM-L6-v2 is:
    - Small (~90 MB) — fast download on HF Spaces cold starts
    - Effective for symmetric semantic similarity (question ↔ passage)
    - Fully local; no API key or network call after first download
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # Normalise for cosine similarity
    )


def build_vector_store(chunks: List[str], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """
    Embed all chunks and store them in an in-memory FAISS flat index.
    With normalised embeddings, FAISS inner-product == cosine similarity.
    """
    if not chunks:
        raise ValueError("Cannot build a vector store from zero chunks.")
    return FAISS.from_texts(chunks, embeddings)


def ingest_pdf(
    file_bytes: bytes,
    embeddings: HuggingFaceEmbeddings,
) -> Tuple[FAISS, int]:
    """
    Full ingestion pipeline: raw PDF bytes → ready-to-query FAISS store.

    Returns
    -------
    vector_store : FAISS
        In-memory index of all embedded chunks.
    chunk_count : int
        Number of chunks indexed (useful for UI feedback).
    """
    text = extract_text_from_pdf(file_bytes)
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("Document produced no text chunks after splitting.")

    vector_store = build_vector_store(chunks, embeddings)
    return vector_store, len(chunks)
