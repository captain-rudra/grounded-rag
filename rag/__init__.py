# Grounded RAG — pipeline modules
# Import these in app.py or use each module directly.
from rag.ingestion import ingest_pdf, get_embeddings_model
from rag.retrieval import retrieve_chunks
from rag.generation import generate_answer
from rag.groundedness import check_groundedness

__all__ = [
    "ingest_pdf",
    "get_embeddings_model",
    "retrieve_chunks",
    "generate_answer",
    "check_groundedness",
]
