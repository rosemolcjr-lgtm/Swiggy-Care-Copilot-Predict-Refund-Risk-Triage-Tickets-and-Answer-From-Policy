import re, pandas as pd
from .predict import predict_one,RISK_THRESHOLD
from .rag import retrieve
from .features import build_features
def _valid(order_id): return bool(re.fullmatch(r"ORD\d{6}",str(order_id or "")))
def get_order_details(order_id):
    """Return a compact operational view for a known order."""
    if not _valid(order_id): return {"error":"Malformed order ID"}
    df=pd.read_csv("data/processed/orders_clean.csv")
    row=df.loc[df.order_id==order_id]
    if row.empty:return {"error":"Order not found"}
    r=row.iloc[0]; delay=int(r.actual_delivery_min-r.promised_eta_min)
    return {"order_id":order_id,"city":r.city,"payment_mode":r.payment_mode,
        "promised_eta_min":int(r.promised_eta_min),"actual_delivery_min":int(r.actual_delivery_min),
        "delay_min":delay,"order_value_inr":int(r.order_value_inr),"membership_level":r.membership_level}
def check_delay_compensation(order_id):
    """Apply policy P01 compensation tiers."""
    d=get_order_details(order_id)
    if "error" in d:return d
    delay=d["delay_min"]; amount=100 if delay>=60 else 50 if delay>=30 else 0
    return {"order_id":order_id,"delay_min":delay,"compensation_inr":amount,"policy_id":"P01"}
def predict_refund_risk(order_id):
    """Return model risk probability and threshold flag for a known order."""
    d=get_order_details(order_id)
    if "error" in d:return d
    df=pd.read_csv("data/processed/orders_clean.csv"); r=df.loc[df.order_id==order_id].iloc[0].to_dict()
    p=predict_one(r)
    return {"order_id":order_id,"risk_probability":p,"risk_flag":p>=RISK_THRESHOLD,"threshold":RISK_THRESHOLD}
def search_policy(query):
    """Retrieve the three most relevant handbook sections."""
    return {"results":retrieve(query,k=3)}
