# RAG report

Section chunk count: 12. Fixed-size chunk count: 15.

Embedding backend: **minilm**. Model: `sentence-transformers/all-MiniLM-L6-v2`.

All embeddings have 384 columns. The section store is saved to `data/processed/policy_store.json`. Retrieval is suitable for frequently changing care rules because policy text can be updated without retraining a classifier. Ticket routing is better handled by supervised classification because it learns ticket-category boundaries from labelled examples.
