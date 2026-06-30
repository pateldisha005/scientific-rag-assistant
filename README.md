# Scientific RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions grounded in a collection of scientific documents. Built with FAISS for vector search, sentence-transformers for local embeddings, and a pluggable LLM backend that works fully offline.

## How RAG works

```
User query
    ↓
[Embed query]  ← same model used at ingestion time
    ↓
[FAISS vector search]  → top-5 most relevant document chunks
    ↓
[Build prompt]  → inject chunks as context
    ↓
[LLM generates answer]  grounded in retrieved text
    ↓
Answer + source citations
```

This prevents hallucination on specialised topics because the model is forced to work from retrieved text, not memorised (potentially stale or wrong) training data.

## Quickstart

```bash
pip install -r requirements.txt

# Add your PDFs to docs/
mkdir docs
# (copy .pdf papers into docs/)

# Index the documents
python ingest.py

# Start the chat
python chat.py
```

If you have no PDFs, `ingest.py` will generate a sample text document automatically so you can test the pipeline immediately.

## LLM backends (tried in order)

| Backend | Setup | Cost |
|---------|-------|------|
| Ollama (local) | `ollama pull mistral && ollama serve` | Free, offline |
| OpenAI | `export OPENAI_API_KEY=sk-...` | ~$0.001/query |
| Stub | Nothing | Free, no real LLM — shows retrieved context |

## Project structure

```
ingest.py        — PDF loading, chunking, embedding, FAISS index build
retriever.py     — semantic search against the FAISS index
llm_backends.py  — Ollama / OpenAI / stub abstraction
rag_pipeline.py  — Retrieve → Augment → Generate pipeline
chat.py          — interactive CLI interface
docs/            — put your PDF papers here
index/           — FAISS index + metadata (generated, git-ignored)
```

## Key design decisions

**Why FAISS + sentence-transformers instead of a managed vector DB?**
Zero external dependencies, runs entirely offline, and is sufficient for document collections under ~100k chunks. For larger corpora, Chroma or Pinecone would be appropriate.

**Why character-level chunking?**
Simple and reliable. Sentence-level or token-level splitting adds complexity without meaningful accuracy gains on dense scientific text where information is distributed evenly across paragraphs.

**Why a stub backend?**
The demo should run with `pip install -r requirements.txt` and nothing else. The stub shows that retrieval is working (you can inspect the chunks) even before any LLM is configured.

## Dependencies

`langchain`, `sentence-transformers`, `faiss-cpu`, `PyMuPDF`, `rich` (optional, for nice output)
