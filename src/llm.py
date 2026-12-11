def build_prompt(query,chunks,history=None,insufficient=False):
    context=[]
    for c in chunks or []:
        tag=c.get("source",c.get("id","UNKNOWN"))
        context.append(f"[{tag}] {c.get('text','')}")
    if history:
        context.extend([f"[MEMORY] {h}" for h in history])
    if insufficient: context=["[INSUFFICIENT] No applicable policy context was retrieved."]
    return f"""Goal: Answer the customer question using the supplied care context.
Context:
{chr(10).join(context)}
Constraint: Answer only from Context, cite the source tag, say plainly when context does not contain the answer, and keep the answer under 80 words.
Format: Answer: <concise answer> [SOURCE]
Example:
Q: How long does UPI refund take?
A: UPI refunds take 2 to 3 business days after approval. [P02]
Q: What is the capital of Australia?
A: No policy found for this question.
Question: {query}
"""
def mock_llm(prompt):
    if "[INSUFFICIENT]" in prompt: return "No policy found for this question."
    import re
    m=re.search(r"^\[(P\d{2}|MEMORY|ORDER)\]\s*(.*?)(?=\n\[(?:P\d{2}|MEMORY|ORDER)\]|\nConstraint:)",prompt,re.M|re.S)
    if not m: return "No policy found for this question."
    tag,txt=m.group(1),m.group(2)
    # Deterministic extractive answer; never adds policy terms not in retrieved text.
    sentence=txt.replace("## ","").strip()
    if len(sentence)>300: sentence=sentence[:297]+"..."
    return f"{sentence} [{tag}]"
