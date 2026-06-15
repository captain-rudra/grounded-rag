"""
Grounded RAG — Streamlit UI
============================
Single-page application that wires together the four pipeline stages:
  ingestion → retrieval → generation → groundedness check

Run locally:
    streamlit run app.py

Deploy to HuggingFace Spaces:
    Push this repo to a Space (SDK: Streamlit) and set HF_TOKEN as a Secret.
"""

import os

import streamlit as st
from dotenv import load_dotenv

# Load .env for local development; on HF Spaces, secrets are injected as env vars.
load_dotenv()

from rag.ingestion import get_embeddings_model, ingest_pdf
from rag.retrieval import retrieve_chunks
from rag.generation import generate_answer
from rag.groundedness import check_groundedness

# ──────────────────────────────────────────────────────────────────────────────
# Page config (must be the first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Grounded RAG — Hallucination-Aware Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* Groundedness score badge */
.badge {
    display: inline-block;
    padding: 5px 18px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.3px;
}
.badge-green { background: #d1f5d3; color: #1a5c1a; border: 1px solid #a3d9a5; }
.badge-amber { background: #fff4cc; color: #7a5c00; border: 1px solid #ffd966; }
.badge-red   { background: #fde0e0; color: #7a1a1a; border: 1px solid #f5b8b8; }

/* Citation cards */
.citation {
    background: #f7f8fa;
    border-left: 4px solid #4a90d9;
    border-radius: 4px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.88rem;
    line-height: 1.5;
    color: #1a1a2e !important;
}
.citation strong { color: #2c5f8a; }

/* Warning banner */
.warn-box {
    background: #fff8e1;
    border: 1px solid #f9a825;
    border-radius: 8px;
    padding: 12px 16px;
    margin-top: 10px;
}
.warn-box ul { margin: 6px 0 0 0; padding-left: 18px; }

/* Answer box */
.answer-box {
    background: #f0f4ff;
    color: #1a1a2e !important;   /* explicit dark text — overrides Streamlit theme */
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 10px;
    font-size: 0.97rem;
    line-height: 1.65;
}
</style>
""",
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Cached resources (shared across all user sessions on HF Spaces)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading embedding model (first run only)…")
def _load_embeddings():
    """
    Load all-MiniLM-L6-v2 once and reuse across all sessions.
    @st.cache_resource keeps the model in memory — no re-download on each query.
    """
    return get_embeddings_model()


# ──────────────────────────────────────────────────────────────────────────────
# Helper: render coloured groundedness badge
# ──────────────────────────────────────────────────────────────────────────────

def _score_badge(score: int) -> str:
    if score >= 70:
        icon, cls = "🟢", "badge-green"
    elif score >= 40:
        icon, cls = "🟡", "badge-amber"
    else:
        icon, cls = "🔴", "badge-red"
    return f'<span class="badge {cls}">{icon} Groundedness Score: {score} / 100</span>'


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline runner
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(question: str, hf_token: str) -> None:
    """Execute Stages 2-4 and render the results in-place."""
    vector_store = st.session_state["vector_store"]

    bar = st.progress(0, text="🔍 Retrieving relevant chunks…")

    # ── Stage 2: Retrieve ────────────────────────────────────────────────────
    try:
        chunk_results = retrieve_chunks(vector_store, question, k=4)
        context_chunks = [text for text, _ in chunk_results]
    except Exception as exc:
        st.error(f"Retrieval error: {exc}")
        bar.empty()
        return

    bar.progress(33, text="🤖 Generating answer…")

    # ── Stage 3: Generate ────────────────────────────────────────────────────
    try:
        answer = generate_answer(question, context_chunks, hf_token)
    except RuntimeError as exc:
        msg = str(exc)
        if "loading" in msg.lower() or "503" in msg:
            st.warning(
                "⏳ **The model is warming up** (cold start on HuggingFace free tier). "
                "Please wait 20–30 seconds and try again."
            )
        else:
            st.error(msg)
        bar.empty()
        return
    except Exception as exc:
        st.error(f"Generation error: {exc}")
        bar.empty()
        return

    bar.progress(66, text="⚖️ Running groundedness check…")

    # ── Stage 4: Groundedness ────────────────────────────────────────────────
    try:
        ground = check_groundedness(answer, context_chunks, hf_token)
    except Exception as exc:
        st.warning(f"Groundedness check failed (showing answer without score): {exc}")
        ground = None

    bar.progress(100, text="Done!")
    bar.empty()

    # ── Display results ──────────────────────────────────────────────────────
    st.divider()

    # Answer
    st.subheader("💬 Answer")
    st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

    if ground is None:
        return

    # Abstained answers: model correctly refused to hallucinate — no numeric score
    if ground.get("is_abstained"):
        st.info(
            "ℹ️ **The document doesn't contain a clear answer to this question.** "
            "The model avoided generating an unsupported response rather than hallucinating."
        )
        return

    # Score badge + explanation
    if ground["score"] is not None:
        st.markdown(_score_badge(ground["score"]), unsafe_allow_html=True)
    if ground.get("explanation"):
        st.caption(f"Judge says: {ground['explanation']}")

    if ground.get("parse_error"):
        st.caption("⚠️ Groundedness JSON could not be fully parsed — score is approximate.")

    # Ungrounded warning
    if not ground["is_grounded"]:
        claims = ground.get("ungrounded_claims", [])
        items = "".join(f"<li>{c}</li>" for c in claims) if claims else ""
        list_html = f"<ul>{items}</ul>" if items else ""
        detail = (
            "Specific unsupported claims are listed below."
            if claims
            else "The groundedness score indicates the answer may not be fully supported."
        )
        st.markdown(
            f'<div class="warn-box">'
            f"⚠️ <strong>This answer may not be fully supported by the document.</strong>"
            f"<br>{detail}"
            f"{list_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Supporting citations
    supported_idxs = ground.get("supported_chunks", [])
    if supported_idxs:
        st.subheader("📎 Supporting Citations")
        for idx in supported_idxs:
            if 0 <= idx < len(context_chunks):
                snippet = context_chunks[idx]
                display = snippet[:450] + ("…" if len(snippet) > 450 else "")
                st.markdown(
                    f'<div class="citation"><strong>Source chunk {idx + 1}</strong><br>{display}</div>',
                    unsafe_allow_html=True,
                )

    # All retrieved chunks (collapsed)
    with st.expander(f"📂 Show all {len(context_chunks)} retrieved chunks"):
        for i, (chunk, sim_score) in enumerate(chunk_results):
            st.markdown(f"**Chunk {i + 1}** &nbsp;·&nbsp; similarity score: `{sim_score:.4f}`")
            st.text(chunk[:600] + ("…" if len(chunk) > 600 else ""))
            if i < len(chunk_results) - 1:
                st.divider()


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> str:
    """
    Render sidebar controls and return the active HF token.

    Token is read exclusively from the HF_TOKEN environment variable:
      - Locally: set it in a .env file (loaded by python-dotenv at startup).
      - HF Spaces: set it as a Space Secret — injected server-side, never shown in the UI.

    No token input box is ever shown to visitors.
    """
    with st.sidebar:
        # Token comes only from env — never from user input in the UI.
        hf_token = os.environ.get("HF_TOKEN", "").strip()

        # ── Document upload ───────────────────────────────────────────────────
        st.markdown("## 📄 Upload a PDF")
        uploaded = st.file_uploader(
            "PDF document", type=["pdf"], label_visibility="collapsed"
        )

        if uploaded is not None:
            if not hf_token:
                st.error(
                    "HF_TOKEN is not set. "
                    "Add it to your `.env` file locally, or set it as a "
                    "Space Secret on HuggingFace Spaces."
                )
            else:
                already_indexed = (
                    st.session_state.get("doc_name") == uploaded.name
                )
                btn_label = (
                    f"Re-index **{uploaded.name}**"
                    if already_indexed
                    else f"Process **{uploaded.name}**"
                )
                if st.button(btn_label, type="primary", use_container_width=True):
                    with st.spinner("Extracting text and building index…"):
                        try:
                            embeddings = _load_embeddings()
                            vs, n_chunks = ingest_pdf(uploaded.read(), embeddings)
                            st.session_state["vector_store"] = vs
                            st.session_state["doc_name"] = uploaded.name
                            st.success(f"Indexed **{n_chunks}** chunks ✓")
                        except ValueError as exc:
                            st.error(str(exc))
                        except Exception as exc:
                            st.error(f"Ingestion error: {exc}")

        if st.session_state.get("doc_name"):
            st.info(f"Active doc: **{st.session_state['doc_name']}**")

        # ── How it works ─────────────────────────────────────────────────────
        st.divider()
        st.markdown(
            "**How it works**\n\n"
            "1. Upload a PDF → text is chunked and embedded (local)\n"
            "2. Your question is embedded → top-4 chunks retrieved from FAISS\n"
            "3. Qwen2.5-7B generates an answer from those chunks only\n"
            "4. A second LLM call acts as a judge, checking every claim "
            "against the sources and returning a 0–100 groundedness score\n"
        )

        # ── Portfolio note ────────────────────────────────────────────────────
        st.divider()
        st.markdown(
            "**About this project**\n\n"
            "A portfolio demo applying *LLM-as-a-Judge* groundedness "
            "evaluation to RAG — motivated by my M.Tech thesis research on "
            "hallucination detection and mitigation in Vision-Language Models.\n\n"
            "Techniques used here mirror claim-level factuality evaluation "
            "(FactScore, G-EVAL) adapted to a document Q&A setting."
        )

    return hf_token


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # Header
    st.title("📚 Grounded RAG")
    st.markdown(
        "**Hallucination-aware document Q&A** — every answer is verified against "
        "your sources with a groundedness score."
    )

    hf_token = render_sidebar()

    # Onboarding / empty state
    if "vector_store" not in st.session_state:
        if hf_token:
            st.info("👈 Upload a PDF in the sidebar and click **Process** to get started.")
        else:
            st.info("👈 Enter your HuggingFace token and upload a PDF to get started.")

        with st.expander("ℹ️ What is groundedness checking?", expanded=True):
            st.markdown(
                """
Standard RAG systems retrieve relevant passages and ask the LLM to answer from
them — but the LLM can still hallucinate facts not in the retrieved text.

**Grounded RAG** adds a verification step after generation:

| What you see | What it means |
|---|---|
| 🟢 Score ≥ 70 | Answer is well-supported by the document |
| 🟡 Score 40–69 | Partially supported; some claims may be inferred |
| 🔴 Score < 40 | Answer is not reliably grounded — treat with caution |
| ⚠️ Warning banner | Specific claims were flagged as unsupported |

The evaluator is a **second LLM call** (Qwen2.5-7B, acting as a judge)
that compares each claim in the answer against the retrieved source chunks and
returns a structured JSON report. This is the *LLM-as-a-Judge* paradigm applied
to RAG hallucination detection.
                """
            )
        return

    if not hf_token:
        st.warning(
            "⚠️ **HF_TOKEN is not configured.** "
            "Set it in a `.env` file for local use, or as a Space Secret on HuggingFace Spaces."
        )
        return

    # Q&A form
    st.subheader("Ask a question about your document")
    with st.form("qa_form", clear_on_submit=False):
        question = st.text_area(
            "Question",
            placeholder="What does the document say about…?",
            height=90,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "🔍 Get Grounded Answer", type="primary", use_container_width=True
        )

    if submitted:
        if not question.strip():
            st.warning("Please type a question before submitting.")
        else:
            run_pipeline(question.strip(), hf_token)


if __name__ == "__main__":
    main()
