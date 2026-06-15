"""
Stage 3 — Generation
Build a context-grounded prompt and call the HuggingFace Inference API to produce
an answer strictly limited to the retrieved source chunks.

The system prompt explicitly prohibits fabrication: the model must say it doesn't
know rather than hallucinate.  This is the first line of defence; the groundedness
check (Stage 4) is the verification layer.
"""

from typing import List

from huggingface_hub import InferenceClient

MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"

_SYSTEM_PROMPT = (
    "You are a precise, citation-aware document Q&A assistant. "
    "Answer the user's question using ONLY the information in the provided context chunks. "
    "Do NOT add information from your training data or general knowledge. "
    "If the context does not contain enough information to answer the question fully, "
    "state clearly: \"I don't have enough information in the provided document to answer this.\""
)


def _format_context(chunks: List[str]) -> str:
    """Number each chunk so the groundedness judge can reference them by index."""
    return "\n\n".join(
        f"[Chunk {i + 1}]\n{chunk}" for i, chunk in enumerate(chunks)
    )


def generate_answer(
    question: str,
    context_chunks: List[str],
    hf_token: str,
) -> str:
    """
    Generate a grounded answer for `question` using only `context_chunks`.

    Parameters
    ----------
    question : str
        The user's question.
    context_chunks : List[str]
        Retrieved document passages (from Stage 2).
    hf_token : str
        HuggingFace API token (free tier is sufficient).

    Returns
    -------
    str
        The model's answer, trimmed of whitespace.

    Raises
    ------
    RuntimeError
        On API errors (invalid token, rate limits, model unavailability).
    """
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is not set. "
            "Get a free token at huggingface.co/settings/tokens."
        )

    client = InferenceClient(model=MODEL_ID, token=hf_token)

    user_message = (
        f"Context chunks from the document:\n\n"
        f"{_format_context(context_chunks)}\n\n"
        f"Question: {question}\n\n"
        f"Answer based strictly on the context above:"
    )

    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=600,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()

    except Exception as exc:
        error_str = str(exc)
        if "401" in error_str or "Unauthorized" in error_str:
            raise RuntimeError(
                "Invalid HuggingFace token (401). "
                "Check your HF_TOKEN at huggingface.co/settings/tokens."
            ) from exc
        if "429" in error_str or "rate" in error_str.lower():
            raise RuntimeError(
                "HuggingFace rate limit reached. "
                "Wait a moment and try again, or upgrade your plan."
            ) from exc
        if "503" in error_str or "loading" in error_str.lower():
            raise RuntimeError(
                "Model is currently loading (503). "
                "HuggingFace free tier cold-starts models after inactivity. "
                "Please wait ~30 seconds and try again."
            ) from exc
        raise RuntimeError(f"Generation failed: {error_str}") from exc
