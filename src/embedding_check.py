"""Verify that the assignment's real MiniLM backend is installed and usable."""
from .embeddings import Embedder, MODEL_NAME

if __name__ == "__main__":
    encoder = Embedder()
    if encoder.backend != "minilm":
        raise SystemExit("MiniLM is not active. In PowerShell set $env:SWIGGY_EMBEDDING_BACKEND='minilm' and retry.")
    vectors = encoder.encode(["A late food delivery", "A UPI payment refund"])
    print(f"Backend: {encoder.backend}")
    print(f"Model: {MODEL_NAME}")
    print(f"Embedding shape: {vectors.shape}")
    assert vectors.shape == (2, 384)
