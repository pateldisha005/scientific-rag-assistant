"""
Interactive CLI chat interface for the RAG assistant.

Usage:
    python chat.py

Commands during chat:
    /sources  — show source documents for last answer
    /chunks   — show raw retrieved passages
    /quit     — exit
"""

import os
import sys

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    from rich import print as rprint
    RICH = True
except ImportError:
    RICH = False

from rag_pipeline import query

console = Console() if RICH else None


def print_answer(result: dict):
    answer  = result["answer"]
    sources = result["sources"]

    if RICH:
        console.print(Panel(Markdown(answer), title="Answer", border_style="green"))
        console.print(f"[dim]Sources: {', '.join(sources) if sources else 'none'}[/dim]\n")
    else:
        print("\nAnswer:")
        print(answer)
        print(f"\nSources: {', '.join(sources) if sources else 'none'}\n")


def check_index():
    if not os.path.exists("index/faiss.index"):
        print("No index found. Running ingestion first...")
        from ingest import ingest
        ingest()


def main():
    check_index()

    print("\nScientific RAG Assistant")
    print("Ask questions about your documents. Type /quit to exit.\n")

    last_result = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            break

        if user_input == "/sources" and last_result:
            print("Sources:", ", ".join(last_result["sources"]))
            continue

        if user_input == "/chunks" and last_result:
            for i, chunk in enumerate(last_result["chunks"], 1):
                print(f"\n[{i}] {chunk['source']} (score={chunk['score']:.3f})")
                print(chunk["text"][:300] + "...")
            continue

        print("Thinking...\n")
        last_result = query(user_input)
        print_answer(last_result)


if __name__ == "__main__":
    main()
