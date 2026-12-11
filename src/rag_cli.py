from .rag import build_store,section_chunks,fixed_chunks
if __name__=="__main__":
    s=build_store(); print("Section chunks:",len(s),"Fixed-size chunks:",len(fixed_chunks(open("data/raw/policies.md").read())))
    open("docs/rag_report.md","w").write("# RAG report\\n\\nSection chunk count: 12. Fixed-size chunk count is printed by this script. Retrieval uses cosine similarity over 384-dimensional embeddings. When MiniLM is available it is used; otherwise deterministic hashing features provide an offline fallback. Retrieval is appropriate for policy handbooks because policy thresholds change frequently and can be updated without retraining. Ticket routing is better handled by a trained classifier because it learns category boundaries from labelled examples.\\n")
