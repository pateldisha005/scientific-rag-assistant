"""
Document ingestion pipeline.

Loads PDF papers from the docs/ folder, splits them into overlapping chunks,
embeds each chunk with a local sentence-transformer model, and stores the
resulting FAISS vector index on disk.

No API key required — embeddings run locally via sentence-transformers.
"""

import os
import pickle
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

DOCS_DIR   = "docs"
INDEX_PATH = "index/faiss.index"
META_PATH  = "index/metadata.pkl"

EMBED_MODEL = "all-MiniLM-L6-v2"   # 22MB, runs on CPU, good accuracy/speed trade-off
CHUNK_SIZE  = 512    # characters per chunk
CHUNK_OVERLAP = 64   # overlap to preserve context across chunk boundaries


def extract_text_from_pdf(path: str) -> str:
    doc = fitz.open(path)
    return "\n".join(page.get_text() for page in doc)


def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """
    Splits text into overlapping windows.
    Simple character-level splitting — fast and works well for dense scientific text.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 50]  # drop near-empty chunks


def ingest(docs_dir=DOCS_DIR):
    os.makedirs("index", exist_ok=True)
    pdf_files = list(Path(docs_dir).glob("**/*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {docs_dir}/")
        print("Add scientific papers (.pdf) to the docs/ folder, then re-run ingest.py")
        _create_sample_docs(docs_dir)
        return

    print(f"Found {len(pdf_files)} PDF(s). Extracting text...")
    all_chunks = []
    metadata   = []

    for pdf_path in pdf_files:
        text   = extract_text_from_pdf(str(pdf_path))
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            metadata.append({"source": pdf_path.name, "chunk_id": i})
        print(f"  {pdf_path.name}: {len(chunks)} chunks")

    print(f"\nEmbedding {len(all_chunks)} chunks with '{EMBED_MODEL}'...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(all_chunks, show_progress_bar=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner product = cosine similarity (since normalized)
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadata": metadata}, f)

    print(f"\nIndex saved: {len(all_chunks)} chunks across {len(pdf_files)} document(s)")


def _create_sample_docs(docs_dir: str):
    """Creates a small plain-text sample document so the demo runs out of the box."""
    os.makedirs(docs_dir, exist_ok=True)
    sample_text = """
Remote Sensing and Land Cover Classification: An Overview

Remote sensing satellites such as Sentinel-2 capture reflected solar radiation
across multiple spectral bands. By analysing these bands, researchers can infer
surface properties including vegetation density, water presence, and urban extent.

The Normalized Difference Vegetation Index (NDVI) is computed as:
  NDVI = (NIR - Red) / (NIR + Red)
Values close to 1.0 indicate dense healthy vegetation; values near 0 or negative
indicate bare soil, water, or built-up surfaces.

Machine Learning for Land Cover Classification
Random Forest classifiers have proven highly effective for multispectral
classification tasks. Each pixel is treated as a feature vector of band
reflectances and spectral indices. The classifier learns decision boundaries
from a labelled training set and generalises to full scenes.

Environmental Monitoring Applications
Satellite-derived land cover maps are used to track deforestation, estimate
carbon stocks, monitor urban expansion, and assess crop health. Sentinel-2's
10-metre spatial resolution allows sub-field-level agricultural analysis.

Retrieval-Augmented Generation for Scientific Q&A
Large language models can hallucinate facts when queried on specialised topics.
RAG systems address this by first retrieving relevant document passages via
semantic search, then grounding the model's answer in those passages. This
dramatically reduces factual errors on domain-specific questions.
    """
    # Write as a text file readable by fitz
    txt_path = os.path.join(docs_dir, "sample_overview.txt")
    with open(txt_path, "w") as f:
        f.write(sample_text)
    print(f"Sample document written to {txt_path}")
    print("Re-run ingest.py or use query.py — the text file will be indexed automatically.")


if __name__ == "__main__":
    ingest()
