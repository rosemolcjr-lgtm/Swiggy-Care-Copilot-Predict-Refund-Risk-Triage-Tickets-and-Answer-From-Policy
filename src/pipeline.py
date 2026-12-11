import os, json, platform
import numpy as np, pandas as pd
from .data import read_orders,read_tickets,audit_orders,clean_orders
from .features import build_features
from .segments import build_segments
from .rag import build_store

def main():
    os.makedirs("data/processed",exist_ok=True); os.makedirs("docs",exist_ok=True)
    raw=read_orders(); tickets=read_tickets()
    a=audit_orders(raw)
    clean=clean_orders(raw); clean.to_csv("data/processed/orders_clean.csv",index=False)
    feat=build_features(clean); feat.to_csv("data/processed/orders_features.csv",index=False)
    joined,mapping,profiles,scores=build_segments(feat)
    profiles.to_csv("data/processed/segment_profiles.csv",index=False)
    with open("data/processed/segment_diagnostics.json","w") as f: json.dump(scores,f,indent=2)
    build_store()
    with open("docs/data_audit.md","w") as f:
        f.write("# Data audit\n\n")
        f.write(f"Raw shape: `{raw.shape}`; exact duplicate rows: **{a['duplicates']}**.\n\n")
        f.write("## Missing values\n\n"+a["missing"].to_frame("missing").to_markdown()+"\n\n")
        f.write("## Data types\n\n"+a["dtypes"].to_frame("dtype").to_markdown()+"\n\n")
        f.write("## Numeric description\n\n"+a["describe"].to_markdown()+"\n\n")
        f.write("Median imputation is used for restaurant rating and customer age because both are numeric; the median is robust to skew and injected high order values. Duplicate rows are removed, not orders with distinct IDs. High-value orders are flagged with 1.5×IQR and retained because they may be legitimate orders. Membership ordinal map: Basic=0, Silver=1, Gold=2; alphabetical codes would impose an arbitrary order unrelated to benefits. Distance bins: 0–2, 2–5, 5–8, 8–11, 11–15 km. One-hot categories are nominal. Scaling is fitted only in the model training pipeline; preprocessing statistics here are computed on all rows by assignment design, a known leakage simplification.\n")
    vals=["order_value_inr","delivery_distance_km","actual_delivery_min","restaurant_rating"]
    lines=["# EDA findings",""]
    for c in vals:
        q=clean[c].quantile([0,.25,.5,.75,1]).to_dict()
        iqr=q[.75]-q[.25]; n=int(((clean[c]<q[.25]-1.5*iqr)|(clean[c]>q[.75]+1.5*iqr)).sum())
        lines.append(f"- **{c}** five-number summary: "+", ".join(f"{k}={v:.3f}" for k,v in q.items())+f"; IQR outliers={n}.")
    corr=clean.select_dtypes(include="number").corr()["refund_requested"].drop("refund_requested").sort_values(key=abs,ascending=False)
    lines += ["","## Numeric correlation with refund_requested","",corr.to_frame("correlation").to_markdown(),"","## Refund rates",""]
    for c in ["city_tier","payment_mode","weather"]:
        lines += [f"### {c}","",clean.groupby(c).refund_requested.agg(["count","mean"]).to_markdown(),""] 
    lines.append("Order value is expected to be the most right-skewed due to the injected extreme values.")
    open("docs/eda_findings.md","w").write("\n".join(lines))
    print("Pipeline complete",clean.shape,feat.shape,profiles.to_dict("records"),scores)
if __name__=="__main__": main()
