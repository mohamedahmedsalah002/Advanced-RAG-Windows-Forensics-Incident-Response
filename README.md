# Advanced RAG — Windows Forensics & Incident Response

A production-style **Retrieval-Augmented Generation (RAG)** system built on two cybersecurity books, featuring structure-aware chunking, FAISS vector search, SQLite metadata, few-shot prompting, and a Streamlit UI powered by Groq or OpenAI.

---

## What it does

You ask a question like *"How do you investigate persistence on a compromised host?"* and the system:

1. Embeds your question with `BAAI/bge-small-en-v1.5`
2. Searches 766 indexed chunks via FAISS (cosine similarity)
3. Fetches full chunk text + metadata from SQLite
4. Injects 3 expert-level few-shot Q&A examples into the prompt
5. Streams the answer from Groq (Llama 3.3 70B) or OpenAI
6. Shows citations: book title, section, page range

---

## Project structure

```
├── ingest/                  # Phase 1 — PDF text extraction
│   └── extract_pdf.py       # Reads PDFs from data/raw/, writes chunks_raw.jsonl
│
├── chunking/                # Phase 2 — Structure-aware chunking
│   └── structure_aware.py   # Splits by headings, ~250–450 tokens, 12% overlap
│
├── indexes/                 # Phase 3 — Embedding + FAISS + SQLite
│   ├── build_index.py       # Embeds chunks, builds faiss.index + metadata.sqlite
│   └── verify_index.py      # End-to-end verification: FAISS → id_map → SQLite
│
├── retriever/               # Query-time retrieval
│   └── search.py            # Embed query → FAISS search → fetch from SQLite
│
├── prompts/                 # Prompt engineering
│   ├── few_shot_examples.json   # 15 expert Q&A pairs (Windows Forensics & IR)
│   └── few_shot_loader.py       # Builds full LLM prompt with few-shot + context
│
├── api/                     # User interface
│   └── streamlit_app.py     # Streamlit UI (Groq + OpenAI support, streaming)
│
├── data/
│   ├── raw/                 # Put your PDF books here
│   └── processed/           # chunks_raw.jsonl and chunks.jsonl (auto-generated)
│
├── storage/                 # FAISS index + SQLite (auto-generated)
├── models/                  # Local embedding model (auto-downloaded)
├── config.yaml              # Model name, embedding dim, batch size, paths
├── docker-compose.yml       # Docker setup for the index build pipeline
├── Dockerfile
└── requirements.txt
```

---

## Books used

| Book | Domain |
|------|--------|
| *Effective Threat Investigation for SOC Analysts* — Mostafa Yahia | SOC, Windows Event Logs, Threat Investigation |
| *Practical Windows Forensics* — Shaaban & Sapronov | DFIR, Registry, Memory, NTFS Forensics |

---

## Quickstart

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your PDFs

```
data/raw/
├── Effective Threat Investigation for SOC Analysts .pdf
└── practical_windows_forensic.pdf
```

### 3. Run Phase 1 — Extract text from PDFs

```bash
python -m ingest.extract_pdf
# Output: data/processed/chunks_raw.jsonl (616 page-level chunks)
```

### 4. Run Phase 2 — Structure-aware chunking

```bash
python -m chunking.structure_aware
# Output: data/processed/chunks.jsonl (828 retrieval-ready chunks)
```

### 5. Run Phase 3 — Build FAISS index (Docker)

```bash
docker compose build rag-app
docker compose run --rm rag-app python indexes/build_index.py
# Output: storage/faiss.index, storage/id_map.json, storage/metadata.sqlite
```

Copy storage artifacts to local folder:

```bash
docker run --rm \
  -v advancedrag_rag_storage:/storage \
  -v $(pwd)/storage:/dest \
  alpine sh -c "cp /storage/* /dest/"
```

### 6. Download embedding model locally

```bash
docker run --rm \
  -v $(pwd)/models:/models_out \
  advancedrag-rag-app \
  bash -c "python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5').save('/models_out/bge-small-en-v1.5')\""
```

### 7. Run the Streamlit UI

```bash
streamlit run api/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501), select **Groq** or **OpenAI** in the sidebar, paste your API key, and ask.

---

## Configuration

Edit `config.yaml` to change the embedding model, batch size, or FAISS index type:

```yaml
versions:
  EMBEDDING_MODEL_NAME: BAAI/bge-small-en-v1.5
  EMBEDDING_MODEL_LOCAL_PATH: models/bge-small-en-v1.5
  EMBEDDING_DIM: 384

pipeline:
  batch_size: 64
  normalize_embeddings: true

faiss:
  index_type: flatip   # flatip (exact) | hnsw (approximate, faster at scale)
```

---

## LLM Providers

| Provider | Key prefix | Recommended model | Notes |
|----------|-----------|-------------------|-------|
| Groq | `gsk_...` | `llama-3.3-70b-versatile` | Free tier, very fast |
| OpenAI | `sk-...` | `gpt-4o-mini` | Paid |

---

## Tech stack

| Component | Technology |
|-----------|-----------|
| PDF extraction | `pdfplumber` |
| Chunking | Custom structure-aware (headings + code-block aware) |
| Embeddings | `BAAI/bge-small-en-v1.5` via `sentence-transformers` |
| Vector DB | `faiss-cpu` (IndexFlatIP) |
| Metadata DB | SQLite (built-in, no server needed) |
| LLM | Groq (Llama 3.3 70B) / OpenAI |
| UI | Streamlit |
| Containerization | Docker + Docker Compose |
