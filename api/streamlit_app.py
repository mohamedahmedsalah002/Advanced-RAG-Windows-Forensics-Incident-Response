"""
Advanced RAG — Streamlit UI
Run with:
    streamlit run api/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from openai import OpenAI

from prompts.few_shot_loader import build_few_shot_prompt, load_examples
from retriever.search import Retriever, RetrievedChunk

# ── Provider config ───────────────────────────────────────────────────────────
PROVIDERS = {
    "Groq (free, fast)": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        "key_hint": "gsk_...",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        "key_hint": "sk-...",
    },
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Advanced RAG – Windows Forensics & IR",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-title  { font-size: 2rem; font-weight: 700; margin-bottom: 0; }
    .sub-title   { font-size: 1rem; color: #888; margin-top: 0; margin-bottom: 1.5rem; }
    .chunk-card  { background: #1e1e2e; border-left: 4px solid #7c3aed;
                   border-radius: 8px; padding: 0.9rem 1rem; margin-bottom: 0.7rem; }
    .chunk-meta  { font-size: 0.75rem; color: #a78bfa; margin-bottom: 0.4rem; }
    .chunk-score { font-size: 0.7rem; color: #6ee7b7; float: right; }
    .chunk-text  { font-size: 0.85rem; color: #e2e8f0; white-space: pre-wrap; }
    .answer-box  { background: #0f172a; border-radius: 10px;
                   padding: 1.2rem 1.4rem; color: #f1f5f9; font-size: 0.95rem;
                   line-height: 1.7; border: 1px solid #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/cyber-security.png", width=64)
    st.markdown("## ⚙️ Settings")

    provider_name = st.selectbox("LLM Provider", list(PROVIDERS.keys()), index=0)
    provider = PROVIDERS[provider_name]

    api_key = st.text_input(
        "API Key",
        type="password",
        placeholder=provider["key_hint"],
        help="Key is used only for this session and never stored.",
    )

    model_choice = st.selectbox("Model", provider["models"], index=0)

    st.markdown("---")

    top_k = st.slider("Top-K chunks to retrieve", min_value=1, max_value=10, value=5)
    n_shots = st.slider("Few-shot examples", min_value=0, max_value=5, value=3)

    topic_options = ["Auto", "Windows Forensics", "Incident Response", "Scenario"]
    topic_filter_sel = st.selectbox("Few-shot topic bias", topic_options, index=0)
    topic_filter = None if topic_filter_sel == "Auto" else topic_filter_sel

    st.markdown("---")
    st.markdown("**Pipeline**")
    st.markdown("📄 `data/processed/chunks.jsonl`")
    st.markdown("🧠 `BAAI/bge-small-en-v1.5` (384-dim)")
    st.markdown("🗂️ `storage/faiss.index`")
    st.markdown("🗃️ `storage/metadata.sqlite`")
    st.markdown("---")
    st.caption("Advanced RAG · Windows Forensics & IR")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🔍 Advanced RAG</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Windows Forensics & Incident Response — Ask questions, get grounded answers with citations.</p>',
    unsafe_allow_html=True,
)

# ── Load retriever (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading FAISS index and embedding model…")
def get_retriever() -> Retriever:
    return Retriever()


try:
    retriever = get_retriever()
except FileNotFoundError as e:
    st.error(
        f"⚠️ Storage artifacts not found: {e}\n\n"
        "Run `docker compose run --rm rag-app python indexes/build_index.py` first."
    )
    st.stop()

# ── Query input ───────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "Ask a question",
        placeholder="e.g. How do you detect lateral movement using Windows event logs?",
        label_visibility="collapsed",
    )
with col_btn:
    ask_btn = st.button("Ask ➜", use_container_width=True, type="primary")

# ── Example questions ─────────────────────────────────────────────────────────
with st.expander("💡 Example questions", expanded=False):
    examples_raw = load_examples()
    cols = st.columns(3)
    for i, ex in enumerate(examples_raw[:9]):
        with cols[i % 3]:
            label = ex["question"] if len(ex["question"]) <= 72 else ex["question"][:72] + "…"
            if st.button(label, key=f"ex_{i}"):
                query = ex["question"]
                ask_btn = True

# ── Main logic ────────────────────────────────────────────────────────────────
if ask_btn and query.strip():
    if not api_key:
        st.warning(f"⚠️ Enter your {provider_name} API key in the sidebar.")
        st.stop()

    left, right = st.columns([3, 2])

    with right:
        st.markdown("### 📚 Retrieved Chunks")
        with st.spinner("Searching knowledge base…"):
            chunks: list[RetrievedChunk] = retriever.search(query, top_k=top_k)

        if not chunks:
            st.info("No relevant chunks found.")
        else:
            for chunk in chunks:
                book_short = Path(chunk.book).stem if chunk.book else "Unknown"
                score_pct = f"{chunk.score * 100:.1f}%"
                section_label = (chunk.section[:60] + "…") if len(chunk.section) > 60 else chunk.section
                preview = chunk.text[:300].replace("\n", " ")
                st.markdown(
                    f"""<div class="chunk-card">
                        <div class="chunk-meta">
                            <b>#{chunk.rank}</b> · {book_short} · pp.{chunk.page_start}–{chunk.page_end}
                            <span class="chunk-score">similarity {score_pct}</span>
                        </div>
                        <div class="chunk-meta">{section_label}</div>
                        <div class="chunk-text">{preview}{"…" if len(chunk.text) > 300 else ""}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    with left:
        st.markdown("### 💬 Answer")

        retrieved_context = "\n\n---\n\n".join(
            f"[Source: {Path(c.book).stem}, pp.{c.page_start}–{c.page_end}, section: {c.section}]\n{c.text}"
            for c in chunks
        )

        prompt = build_few_shot_prompt(
            user_question=query,
            retrieved_context=retrieved_context,
            n_shots=n_shots,
            topic_filter=topic_filter,
        )

        client = OpenAI(api_key=api_key, base_url=provider["base_url"])

        answer_placeholder = st.empty()
        full_answer = ""

        with st.spinner(f"Generating answer with {model_choice}…"):
            try:
                stream = client.chat.completions.create(
                    model=model_choice,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    temperature=0.2,
                    max_tokens=1024,
                )
                for chunk_part in stream:
                    delta = chunk_part.choices[0].delta.content or ""
                    full_answer += delta
                    answer_placeholder.markdown(
                        f'<div class="answer-box">{full_answer}</div>',
                        unsafe_allow_html=True,
                    )
            except Exception as e:
                st.error(f"LLM error: {e}")
                st.stop()

        if chunks:
            st.markdown("#### 📎 Citations")
            for c in chunks:
                st.markdown(f"- {c.citation()}")

        with st.expander("🔬 Inspect full prompt sent to LLM", expanded=False):
            st.code(prompt, language="markdown")

elif ask_btn and not query.strip():
    st.warning("Please enter a question first.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with Streamlit · FAISS · BGE-small-en · Groq / OpenAI · SQLite")
