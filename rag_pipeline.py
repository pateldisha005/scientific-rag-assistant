"""
Core RAG pipeline.

RAG = Retrieve → Augment → Generate

  Retrieve:  find the most relevant document chunks for the query (via FAISS)
  Augment:   inject those chunks into a prompt template as grounding context
  Generate:  pass the augmented prompt to an LLM for a grounded answer

This is the pattern used in production systems like Cursor, Perplexity, and
internal enterprise search tools.
"""

from retriever import retrieve
from llm_backends import generate

PROMPT_TEMPLATE = """\
You are a scientific research assistant. Answer the user's question using ONLY
the provided context passages. If the context does not contain enough information
to answer, say so — do not speculate beyond what is in the context.

Context:
{context}

Question: {question}

Answer:"""


def build_context(chunks: list[dict]) -> str:
    """Formats retrieved chunks into a single context block for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[{i}] (Source: {chunk['source']}, score={chunk['score']:.2f})\n{chunk['text']}")
    return "\n\n".join(parts)


def query(question: str, top_k: int = 5) -> dict:
    """
    Full RAG pipeline for a single question.

    Returns a dict with:
      - 'answer':   the LLM's response
      - 'sources':  list of source document names
      - 'chunks':   the raw retrieved chunks (for inspection)
    """
    chunks  = retrieve(question, top_k=top_k)
    context = build_context(chunks)
    prompt  = PROMPT_TEMPLATE.format(context=context, question=question)
    answer  = generate(prompt)

    sources = sorted({c["source"] for c in chunks})
    return {"answer": answer, "sources": sources, "chunks": chunks}
