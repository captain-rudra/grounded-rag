---
title: Grounded RAG
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.36.0
app_file: app.py
pinned: false
---

# 📚 Grounded RAG — Hallucination-Aware Document Q&A

> *"Don't just answer from documents — prove that you did."*

A production-quality RAG system that goes beyond standard pipelines by **verifying
every answer against its sources** before showing it to the user. Built as a
portfolio project connecting document Q&A engineering with M.Tech research in
VLM hallucination mitigation.

**Live demo:** https://huggingface.co/spaces/Subhadip999/grounded-rag


![Grounded RAG - a Hugging Face Space by Subhadip999_page-0001](https://cdn-uploads.huggingface.co/production/uploads/67ea54d56c7216f5bfe11061/gmd_L41VMiGJXJGXuP84r.jpeg)

![Grounded RAG - a Hugging Face Space 2_page-0001](https://cdn-uploads.huggingface.co/production/uploads/67ea54d56c7216f5bfe11061/xl2O2VETDxkarpPINdAbI.jpeg)

![Grounded RAG - a Hugging Face Space3_page-0001](https://cdn-uploads.huggingface.co/production/uploads/67ea54d56c7216f5bfe11061/52U2QDYshaOp12kPlTk_m.jpeg)

---

## The Problem

Standard RAG systems retrieve relevant passages and ask an LLM to answer from
them — but the LLM can still hallucinate facts not present in the retrieved text.
The model's parametric training knowledge bleeds through, producing answers that
*sound* grounded but aren't.

**Grounded RAG** adds a verification layer after generation: a second LLM call
acts as an independent judge, checking every claim against the source chunks and
returning a structured groundedness report.

---

## How the Groundedness Check Works

The key differentiator is **Stage 4: LLM-as-a-Judge Groundedness Evaluation**.

```
Generated Answer
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│  GROUNDEDNESS JUDGE PROMPT                                  │
│                                                             │
│  "For each claim in the answer, check whether it is         │
│   explicitly stated or clearly implied in the source        │
│   chunks. Do NOT credit plausible inferences or general     │
│   knowledge not in the chunks."                             │
│                                                             │
│  → Returns structured JSON:                                 │
│    • score (0-100)                                          │
│    • supported_chunks (which passages back the answer)      │
│    • ungrounded_claims (exact phrases not in sources)       │
│    • is_grounded (bool)                                     │
│    • explanation (one-sentence rationale)                   │
└─────────────────────────────────────────────────────────────┘
```

Score thresholds displayed to the user:

| Badge | Score | Meaning |
|-------|-------|---------|
| 🟢 Green | ≥ 70 | Answer is well-supported |
| 🟡 Amber | 40–69 | Partially supported; some claims may be inferred |
| 🔴 Red | < 40 | Not reliably grounded — treat with caution |
| ⚠️ Warning | — | Specific claims flagged as unsupported |

---

## Architecture

```mermaid
flowchart TD
    A["👤 User uploads PDF"] --> B["📄 Text Extraction\n(PyPDF)"]
    B --> C["✂️ Text Chunking\nRecursiveCharacterTextSplitter\n~500 tokens / 50 overlap"]
    C --> D["🔢 Embedding\nall-MiniLM-L6-v2\n(local, CPU)"]
    D --> E[("🗄️ FAISS\nVector Store\n(in-memory)")]

    F["❓ User Question"] --> G["🔢 Query Embedding\n(same model)"]
    G --> H["🔍 Similarity Search\ntop-k = 4"]
    E --> H
    H --> I["📋 Retrieved Context Chunks"]

    I --> J["🤖 LLM Generation\nQwen2.5-7B-Instruct\n(HF Inference API)"]
    F --> J
    J --> K["💬 Generated Answer"]

    K --> L["⚖️ Groundedness Check\nLLM-as-a-Judge\n(second LLM call)"]
    I --> L
    L --> M["📊 score · citations · flags"]

    K --> N["🖥️ Streamlit UI"]
    M --> N

    style E fill:#e8f4fd,stroke:#4a90d9
    style L fill:#fff3cd,stroke:#f0ad4e
    style M fill:#d4edda,stroke:#28a745
```

---

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Orchestration | LangChain 0.2+ | Modular pipeline, active ecosystem |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Local, fast, ~90 MB, no API cost |
| Vector store | FAISS (CPU, in-memory) | Zero-config, works on HF Spaces free tier |
| LLM | Qwen2.5-7B-Instruct via HF Inference API | Strong instruction-following, free tier |
| UI | Streamlit | Rapid iteration, HF Spaces native |
| Deployment | HuggingFace Spaces | Free hosting, Streamlit SDK support |

---

## Project Structure

```
grounded-rag/
├── app.py                  # Streamlit UI + pipeline orchestration
├── rag/
│   ├── __init__.py
│   ├── ingestion.py        # Stage 1: PDF → chunks → FAISS
│   ├── retrieval.py        # Stage 2: query → top-k chunks
│   ├── generation.py       # Stage 3: chunks + question → answer (Qwen)
│   └── groundedness.py     # Stage 4: LLM-as-a-Judge verification
├── .streamlit/
│   └── config.toml         # Disables noisy file-watcher warnings
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Local Setup

### Prerequisites
- Python 3.10+
- A free HuggingFace account and token

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/grounded-rag.git
cd grounded-rag
```

### 2. Create and activate a virtual environment

```bash
# Windows PowerShell
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First install takes 3–5 minutes (PyTorch is the large download).

### 4. Set your HuggingFace token

```bash
cp .env.example .env
# Edit .env — replace hf_your_token_here with your real token
```

Get a free **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

### 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` → upload a PDF → ask a question.

---

## Deploying to HuggingFace Spaces

> **Recruiters visit the Space link and use the app immediately — no token
> input box is shown.** The HF_TOKEN is set as a server-side Secret and never
> exposed to the browser.

### Step 1 — Create a new Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Fill in:
   - **Owner:** your HF username
   - **Space name:** `grounded-rag` (or any name)
   - **License:** MIT
   - **SDK:** Streamlit ← important
   - **Visibility:** Public (required for free tier)
3. Click **Create Space**

### Step 2 — Add your HF token as a Secret

> Secrets are server-side environment variables. They are **never visible to
> visitors** and are not stored in your git repo.

1. In your Space → click **Settings** tab
2. Scroll to **Variables and Secrets**
3. Click **New secret**
4. Name: `HF_TOKEN`  Value: your HuggingFace token (starts with `hf_`)
5. Click **Save**

The app reads `os.environ.get("HF_TOKEN")` at startup — when the secret is set,
the token input box in the sidebar is automatically hidden from visitors.

### Step 3 — Push your code

Run these commands from your local project directory:

```bash
# One-time: initialise git (skip if already a repo)
git init
git add .
git commit -m "Initial commit: Grounded RAG"

# Add the Space as a remote
# Replace YOUR_USERNAME and YOUR_SPACE_NAME
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME

# Push
git push space main
```

If prompted for credentials:
- **Username:** your HuggingFace username
- **Password:** a HuggingFace token with **Write** scope
  (create one at huggingface.co/settings/tokens → New token → Write)

### Step 4 — Watch the build

1. Go to your Space URL: `https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME`
2. Click the **Logs** tab to watch the build
3. Typical build time: **3–5 minutes** (installing PyTorch + sentence-transformers)
4. When you see `Running on https://...` in the logs, the Space is live

### Step 5 — Verify it works

1. Open the Space URL in an incognito window (to simulate a recruiter visit)
2. You should see the app with **no token input box**
3. Upload a PDF and ask a question — the answer and groundedness score should appear

### Updating the Space

Any time you push to `space/main`, HF Spaces rebuilds automatically:

```bash
git add .
git commit -m "your change"
git push space main
```

### Troubleshooting

| Symptom | Fix |
|---------|-----|
| Build fails with `ModuleNotFoundError` | Check `requirements.txt` is in the repo root |
| Token input box still visible | Confirm the Secret is named exactly `HF_TOKEN` |
| "Model is warming up" on first query | Normal — free tier cold-starts after inactivity; retry after 30s |
| 429 rate limit error | HF free tier: ~150 requests/hour; wait and retry |
| PDF shows "No text could be extracted" | Use a text-based PDF (not a scanned image) |

---

## Connection to Hallucination-Mitigation Research

This project applies ideas from my M.Tech research in **Vision-Language Model
(VLM) hallucination detection and mitigation**.

| Research concept | Implementation here |
|-----------------|---------------------|
| **LLM-as-a-Judge** (Zheng et al., 2023) | The groundedness check is a second LLM call rating the answer on a structured rubric — same paradigm used in VLM evaluation |
| **Claim-level factuality** (FactScore, Min et al., 2023) | The judge prompt evaluates *individual claims* in the answer, not the answer holistically |
| **Reference-based evaluation** (G-EVAL, Liu et al., 2023) | The judge is given explicit reference material (retrieved chunks) and must cite which chunks support which claims |
| **Hallucination taxonomy** (VLMs) | The `ungrounded_claims` field surfaces specific unsupported phrases — analogous to attribute-level hallucination detection in image captioning |

The core insight bridging VLM research and RAG: in both settings, a model
generates text that *appears* to be faithful to a reference (an image or a
document) but may insert parametric knowledge not present in that reference.
Automated claim-level judges provide a scalable verification signal in both domains.

---

## Limitations & Future Work

- **Scanned PDFs:** No OCR support — use text-based PDFs only
- **Rate limits:** HF free tier ~150 requests/hour; heavy demo use may hit 429s
- **Judge reliability:** The LLM judge can itself hallucinate on ambiguous answers
- **Planned:** persistent vector store (ChromaDB), OCR support, dedicated lighter judge model, multi-document Q&A

---

## License

MIT — see `LICENSE`.

---

*Built by Subhadip Sardar · M.Tech Researcher · IIIT Allahabad*
*Research area: Hallucination detection and mitigation in Vision-Language Models*
