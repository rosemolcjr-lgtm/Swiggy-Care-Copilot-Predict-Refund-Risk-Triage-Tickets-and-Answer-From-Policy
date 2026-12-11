"""384-dimensional sentence vectors. Uses MiniLM when installed; deterministic hashing fallback keeps offline demos runnable."""
import numpy as np
class Embedder:
    def __init__(self):
        self.model=None
        try:
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        except Exception:
            self.model=None
    def encode(self,texts):
        if isinstance(texts,str): texts=[texts]
        if self.model is not None:
            arr=np.asarray(self.model.encode(texts,convert_to_numpy=True,normalize_embeddings=False),dtype=np.float32)
            assert arr.shape[1]==384
            return arr
        from sklearn.feature_extraction.text import HashingVectorizer
        hv=HashingVectorizer(n_features=384,alternate_sign=False,norm=None,ngram_range=(1,2))
        arr=hv.transform([str(t) for t in texts]).toarray().astype(np.float32)
        norms=np.linalg.norm(arr,axis=1,keepdims=True); return arr/np.maximum(norms,1e-12)
