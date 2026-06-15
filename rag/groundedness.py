"""
Stage 4 — Groundedness Check  (the key differentiating feature)

Implements LLM-as-a-Judge for groundedness: a second LLM call that acts as an
independent evaluator, comparing every claim in the generated answer against the
retrieved source chunks.

Why a second LLM call?
-----------------------
The generating model (Stage 3) has seen the context, but it was trained on web
data and may "hallucinate" plausible facts not present in the document.  By using
the *same* (or a separate) model purely in evaluation mode — with a strict judge
prompt and lower temperature — we get an independent signal on whether the answer
is grounded in the sources.

This mirrors the LLM-as-a-Judge paradigm (Zheng et al., 2023; G-EVAL, Liu et al.,
2023) and claim-level factuality checking (FactScore, Min et al., 2023), applied
here in a RAG setting.

Output schema
-------------
{
    "score":             int,       # 0-100; 100 = every claim fully supported
    "supported_chunks":  List[int], # 0-indexed chunk numbers that support the answer
    "ungrounded_claims": List[str], # specific phrases/claims NOT found in sources
    "is_grounded":       bool,      # True if score >= 50 AND no ungrounded claims
    "explanation":       str,       # one-sentence judge rationale
    "parse_error":       bool,      # True if JSON parsing fell back to heuristics
}
"""

import json
import re
from typing import Any, Dict, List

from huggingface_hub import InferenceClient

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

_JUDGE_SYSTEM = (
    "You are a rigorous groundedness evaluator. "
    "You respond ONLY with valid JSON — no prose, no markdown fences, no extra keys."
)

_JUDGE_TEMPLATE = """\
Evaluate whether the ANSWER below is supported by the SOURCE CHUNKS.

ANSWER:
{answer}

SOURCE CHUNKS (0-indexed):
{chunks}

Rules:
1. A claim is grounded ONLY if a source chunk explicitly states or clearly implies it.
2. Do NOT credit plausible inferences or general knowledge not in the chunks.
3. "I don't know" / "insufficient information" answers are grounded by definition (score 90).

Return ONLY this JSON object — nothing else:
{{
  "score": <integer 0-100, where 100 = every claim fully supported>,
  "supported_chunks": [<0-based indices of chunks that support the answer>],
  "ungrounded_claims": [<exact short phrases from the answer NOT found in any chunk>],
  "is_grounded": <true if score >= 50 and ungrounded_claims is empty>,
  "explanation": "<one sentence rationale>"
}}"""


def _format_chunks(chunks: List[str]) -> str:
    return "\n\n".join(f"[{i}]: {chunk}" for i, chunk in enumerate(chunks))


def check_groundedness(
    answer: str,
    context_chunks: List[str],
    hf_token: str,
) -> Dict[str, Any]:
    """
    Run the LLM judge and return a structured groundedness result dict.

    Falls back to a safe "unverified" result on API or parse errors rather
    than crashing — the UI will surface a warning to the user.
    """
    if not hf_token:
        return _error_result("HF_TOKEN not set — cannot run groundedness check.")

    # Model refused to answer — no score makes sense here; flag it for the UI.
    if _is_abstained_answer(answer):
        return {
            "score": None,
            "is_abstained": True,
            "supported_chunks": [],
            "ungrounded_claims": [],
            "is_grounded": True,
            "explanation": "",
            "parse_error": False,
        }

    client = InferenceClient(model=MODEL_ID, token=hf_token)

    prompt = _JUDGE_TEMPLATE.format(
        answer=answer,
        chunks=_format_chunks(context_chunks),
    )

    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=512,
            temperature=0.05,  # Near-deterministic for consistent JSON output
        )
        raw = response.choices[0].message.content.strip()
        return _parse_response(raw)

    except Exception as exc:
        return _error_result(str(exc))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_abstained_answer(answer: str) -> bool:
    """
    Detect a true 'I don't know' response — only the exact phrase the system
    prompt instructs the model to use when context is insufficient.

    Intentionally narrow: Llama/Qwen answers frequently contain phrases like
    "the context does not explicitly state X, but it does say Y..." which are
    real answers, not abstentions.  Broad substring matching caused those to
    short-circuit to 90/100, bypassing the LLM judge entirely.
    """
    lower = answer.lower().strip()
    # Match only the specific fallback phrase from the generation system prompt
    return "i don't have enough information in the provided document" in lower \
        or "i do not have enough information in the provided document" in lower


def _parse_response(text: str) -> Dict[str, Any]:
    """
    Extract and validate the JSON object from the judge's response.

    Strategy:
    1. Try parsing the raw text directly as JSON.
    2. Extract the first {...} block with regex (handles leading/trailing prose).
    3. Fall back to heuristic score extraction.
    """
    # Strip common markdown fences the model might add despite instructions
    text = re.sub(r"```(?:json)?", "", text).strip()

    # Attempt 1: full text is valid JSON
    try:
        return _validate(json.loads(text))
    except (json.JSONDecodeError, ValueError):
        pass

    # Attempt 2: extract first JSON object from text
    match = re.search(r"\{[\s\S]*?\}", text)
    if match:
        try:
            return _validate(json.loads(match.group()))
        except (json.JSONDecodeError, ValueError):
            pass

    # Attempt 3: heuristic — pull out score field if present
    score_match = re.search(r'"score"\s*:\s*(\d+)', text)
    score = int(score_match.group(1)) if score_match else 0

    return {
        "score": score,
        "supported_chunks": [],
        "ungrounded_claims": ["(parse error — could not extract specific claims)"],
        "is_grounded": False,
        "explanation": "Groundedness evaluation could not be fully parsed.",
        "parse_error": True,
    }


def _validate(data: Dict) -> Dict[str, Any]:
    """Normalise and bounds-check the parsed JSON."""
    score = max(0, min(100, int(data.get("score", 0))))
    supported = [int(i) for i in data.get("supported_chunks", []) if str(i).isdigit()]
    ungrounded = [str(c) for c in data.get("ungrounded_claims", [])]
    # Respect the model's own judgment; if missing, derive from score + claims
    is_grounded = bool(
        data.get("is_grounded", score >= 50 and len(ungrounded) == 0)
    )
    return {
        "score":             score,
        "supported_chunks":  supported,
        "ungrounded_claims": ungrounded,
        "is_grounded":       is_grounded,
        "explanation":       str(data.get("explanation", "")),
        "parse_error":       False,
    }


def _error_result(message: str) -> Dict[str, Any]:
    """Safe sentinel returned when the API call itself fails."""
    return {
        "score":             None,
        "supported_chunks":  [],
        "ungrounded_claims": [],
        "is_grounded":       False,
        "explanation":       f"Groundedness check failed: {message}",
        "parse_error":       False,
    }
