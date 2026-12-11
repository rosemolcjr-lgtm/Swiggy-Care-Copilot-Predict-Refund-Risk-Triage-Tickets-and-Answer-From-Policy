import re
from .text import classify_ticket
from .memory import Memory
from .tools import get_order_details,check_delay_compensation,predict_refund_risk,search_policy
from .llm import build_prompt,mock_llm

def run_agent(message,session=None):
    session=session if session is not None else Memory()
    trace=[]
    if not str(message).strip(): return {"answer":"Please enter a message so I can help.","trace":[]}
    ids=re.findall(r"\bORD\d+\b",str(message),re.I)
    order_id=ids[-1].upper() if ids else None
    if order_id and not re.fullmatch(r"ORD\d{6}",order_id):
        return {"answer":"I could not verify that order ID. Please check it and try again.","trace":[]}
    category,confidence=classify_ticket(message)
    session.add("user",message)
    if order_id: session.key_facts["last_order_id"]=order_id
    remembered=session.key_facts.get("last_order_id")
    lower=message.lower()
    asks_memory=any(w in lower for w in ["remind","which order","my name","what did i ask","earlier"])
    issue_signal=any(w in lower for w in ["late","missing","wrong","debited","payment","refund","cold","stale","spilled","app","freezes","crash","login","otp","food","order","promo","coupon","mobile","number","gold","delivery fee","cash on delivery","cancellation","compensation"])
    is_policy=(not asks_memory) and issue_signal and (category in {"late_delivery","wrong_or_missing_item","payment_failure","refund_status","food_quality","app_or_account"} or any(w in lower for w in ["policy","refund","promo","coupon","mobile","number","gold","delivery fee","cash on delivery","cancellation","compensation","how long"]))
    chosen=[]; facts=[]
    target=order_id or (remembered if any(w in lower for w in ["late","compensation","wait"]) else None)
    if order_id:
        obs=get_order_details(order_id)
        trace.append({"thought":"Validate the supplied order before any dependent tool.","action":"get_order_details","action_input":{"order_id":order_id},"observation":obs})
        if "error" in obs:
            return {"answer":"I couldn't find that order. Please verify the order ID and contact care if it is correct.","trace":trace}
        facts.append(("get_order_details",obs))
        chosen.append(("check_delay_compensation",lambda:check_delay_compensation(order_id)))
        chosen.append(("predict_refund_risk",lambda:predict_refund_risk(order_id)))
    elif target:
        chosen += [("get_order_details",lambda:get_order_details(target)),("check_delay_compensation",lambda:check_delay_compensation(target))]
    if is_policy: chosen.append(("search_policy",lambda:search_policy(message)))
    for name,fn in chosen:
        inp={"order_id":target} if name!="search_policy" else {"query":message}
        obs=fn(); trace.append({"thought":"Use the order or policy tool selected by the explicit routing rules.","action":name,"action_input":inp,"observation":obs})
        facts.append((name,obs))
    if asks_memory:
        recalled=session.recall(message,k=2)
        recall_facts={"recalled_turns":[{"turn":x["turn"],"text":x["text"],"score":x["score"]} for x in recalled]}
        key_facts={"key_facts":session.key_facts}
        if "earlier" in lower or "what did i ask" in lower:
            facts.insert(0,("MEMORY",recall_facts))
            facts.insert(1,("MEMORY",key_facts))
        else:
            facts.insert(0,("MEMORY",key_facts))
            facts.insert(1,("MEMORY",recall_facts))
    if not facts and category=="late_delivery" and remembered:
        facts.append(("MEMORY",{"last_order_id":remembered}))
    chunks=[]
    # Put compensation observations first when a delay/compensation tool was called.
    facts.sort(key=lambda item: 0 if item[0]=="check_delay_compensation" else 1)
    for name,obs in facts:
        if name=="search_policy":
            chunks.extend(obs.get("results",[])[:2])
        else:
            tag="MEMORY" if name=="MEMORY" else "ORDER"
            chunks.append({"source":tag,"text":str(obs)})
    if not chunks:
        answer="I can help with delivery, payment, item, refund or account issues. Please share an order ID if this concerns an order."
    else:
        prompt=build_prompt(message,chunks,history=session.history_for_prompt()[0])
        answer=mock_llm(prompt)
    session.add("AI",answer)
    return {"answer":answer,"trace":trace,"category":category,"confidence":confidence}
