"""
LLM backend abstraction.

Supports three backends, tried in order:
  1. Ollama  — fully local, free, no internet (requires `ollama serve` + a pulled model)
  2. OpenAI  — requires OPENAI_API_KEY env var
  3. Stub    — deterministic template-based fallback, works with zero dependencies

The RAG pipeline calls generate(prompt) without needing to know which backend is active.
"""

import os
import textwrap


def _try_ollama(prompt: str, model: str = "mistral") -> str | None:
    """Calls a locally running Ollama instance."""
    try:
        import requests
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60,
        )
        if response.status_code == 200:
            return response.json().get("response", "").strip()
    except Exception:
        pass
    return None


def _try_openai(prompt: str, model: str = "gpt-3.5-turbo") -> str | None:
    """Calls the OpenAI API if OPENAI_API_KEY is set."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


def _stub_response(prompt: str) -> str:
    """
    Template-based fallback used when no LLM is available.
    Extracts the context block from the prompt and echoes a structured answer.
    This makes the demo runnable without any model installed.
    """
    lines = prompt.split("\n")
    context_lines = []
    in_context = False
    for line in lines:
        if line.strip().startswith("Context:"):
            in_context = True
        elif line.strip().startswith("Question:"):
            in_context = False
        elif in_context:
            context_lines.append(line)

    context_snippet = " ".join(context_lines)[:300]
    return textwrap.dedent(f"""
        [STUB — no LLM backend found]
        Based on the retrieved context, here is a summary:

        {context_snippet}...

        To get a real language-model response:
          Option A (local, free): install Ollama (https://ollama.com), then run:
            ollama pull mistral && ollama serve
          Option B (cloud): set the OPENAI_API_KEY environment variable.
    """).strip()


def generate(prompt: str) -> str:
    """
    Tries backends in priority order: Ollama → OpenAI → Stub.
    """
    result = _try_ollama(prompt)
    if result:
        return result

    result = _try_openai(prompt)
    if result:
        return result

    return _stub_response(prompt)
