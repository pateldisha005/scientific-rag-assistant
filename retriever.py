"""
Semantic retrieval layer.

Embeds the user query with the same model used during ingestion,
then performs approximate nearest-neighbour search against the FAISS index
to return the top-k most relevant document chunks.
"""

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

INDEX_PATH  = "index/faiss.index"
META_PATH   = "index/metadata.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"

_model = None   # module-level singleton — avoids re-loading on each query


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        store = pickle.load(f)
    return index, store["chunks"], store["metadata"]


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    Returns the top-k chunks most semantically similar to the query.

    Each result is a dict with:
      - 'text':   the chunk text
      - 'source': the source document filename
      - 'score':  cosine similarity score (0–1)
    """
    index, chunks, metadata = load_index()
    model = _get_model()

    q_emb = model.encode([query], normalize_embeddings=True).astype(np.float32)
    scores, indices = index.search(q_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "text":   chunks[idx],
            "source": metadata[idx]["source"],
            "score":  float(score),
        })
    return results
