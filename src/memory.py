import re
from .embeddings import Embedder
from .rag import cosine_sim
MAX_CONTEXT_TOKENS=150
class Memory:
    def __init__(self):
        self.buffer=[]; self.key_facts={}; self.vector_turns=[]; self.embedder=Embedder(); self.turn=0
    def add(self,role,text):
        self.buffer.append({"role":role,"text":text})
        if role=="user":
            self.turn+=1
            m=re.search(r"(?:i am|my name is)\s+([A-Z][a-z]+)",text,re.I)
            if m:self.key_facts["name"]=m.group(1)
            m=re.search(r"\bfrom\s+([A-Z][A-Za-z]+)",text)
            if m:self.key_facts["city"]=m.group(1)
            ids=re.findall(r"\bORD\d{6}\b",text)
            if ids:self.key_facts["last_order_id"]=ids[-1]
            self.vector_turns.append({"turn":self.turn,"text":text,"vector":self.embedder.encode([text])[0].tolist()})
    def history_for_prompt(self):
        kept=[]; count=0
        for item in reversed(self.buffer):
            n=len(item["text"].split())+1
            if count+n>MAX_CONTEXT_TOKENS: break
            kept.append(item); count+=n
        return list(reversed(kept)),count,len(kept)<len(self.buffer)
    def recall(self,query,k=2):
        if not self.vector_turns:return []
        q=self.embedder.encode([query])[0]
        vals=[{**x,"score":cosine_sim(q,x["vector"])} for x in self.vector_turns if x["turn"] < self.turn]
        return sorted(vals,key=lambda x:x["score"],reverse=True)[:k]
