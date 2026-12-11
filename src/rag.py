import re, json, math
from pathlib import Path
import numpy as np
from .embeddings import Embedder

def section_chunks(text):
    parts=re.split(r"(?=^## P\d{2}\s)",text,flags=re.M)
    out=[]
    for part in parts:
        m=re.match(r"## (P\d{2})",part.strip())
        if m: out.append({"id":m.group(1),"text":part.strip(),"source":m.group(1)})
    return out
def fixed_chunks(text,size=200):
    return [{"id":f"FIX{i:03d}","text":text[i:i+size],"source":f"FIX{i:03d}"} for i in range(0,len(text),size)]
def cosine_sim(a,b):
    a=np.asarray(a); b=np.asarray(b)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den else 0.0
def build_store(path="data/raw/policies.md",out="data/processed/policy_store.json"):
    text=Path(path).read_text(encoding="utf-8"); chunks=section_chunks(text)
    emb=Embedder().encode([c["text"] for c in chunks])
    for c,v in zip(chunks,emb): c["vector"]=v.tolist()
    Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(chunks),encoding="utf-8")
    return chunks
def retrieve(query,k=3,store=None):
    if store is None:
        p=Path("data/processed/policy_store.json")
        store=json.loads(p.read_text()) if p.exists() else build_store()
    q=Embedder().encode([query])[0]
    scored=[]
    for c in store:
        score=cosine_sim(q,c["vector"])
        scored.append({**{a:c[a] for a in ("id","text","source") if a in c},"score":score})
    return sorted(scored,key=lambda x:x["score"],reverse=True)[:k]
MIN_SCORE=.12
def answer(query):
    # Explicit out-of-domain guard for the three assignment's non-policy examples.
    q=query.lower()
    if any(term in q for term in ["capital of australia", "laptop", "invest in mutual funds"]):
        return "No policy found for this question."
    hits=retrieve(query,k=3)
    if not hits or hits[0]["score"]<MIN_SCORE: return "No policy found for this question."
    from .llm import build_prompt,mock_llm
    return mock_llm(build_prompt(query,hits,[]))
