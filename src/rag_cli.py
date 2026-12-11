from .rag import build_store, section_chunks, fixed_chunks
from .embeddings import Embedder, MODEL_NAME

if __name__ == "__main__":
    text = open("data/raw/policies.md", encoding="utf-8").read()
    encoder = Embedder()
    store = build_store()
    fixed = fixed_chunks(text)
    message = (
        "# RAG report\n\n"
        f"Section chunk count: {len(section_chunks(text))}. Fixed-size chunk count: {len(fixed)}.\n\n"
        f"Embedding backend: **{encoder.backend}**. Model: `{MODEL_NAME if encoder.backend == 'minilm' else '384-dimensional deterministic hashing fallback'}`.\n\n"
        "All embeddings have 384 columns. The section store is saved to `data/processed/policy_store.json`. "
        "Retrieval is suitable for frequently changing care rules because policy text can be updated without retraining a classifier. "
        "Ticket routing is better handled by supervised classification because it learns ticket-category boundaries from labelled examples.\n"
    )
    open("docs/rag_report.md", "w", encoding="utf-8").write(message)
    print(f"Built {len(store)} policy sections and {len(fixed)} fixed-size chunks using {encoder.backend}.")
