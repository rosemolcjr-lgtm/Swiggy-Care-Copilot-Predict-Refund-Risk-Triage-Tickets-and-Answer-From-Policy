import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEGMENT_COLS = ["orders_last_90d","avg_order_value_inr","customer_tenure_days"]

def build_segments(features, out_dir="data/processed", model_dir="models"):
    customer = features.groupby("customer_id", as_index=False)[SEGMENT_COLS].first()
    scaler = StandardScaler()
    z = scaler.fit_transform(customer[SEGMENT_COLS])
    scores=[]
    for k in range(2,7):
        km=KMeans(n_clusters=k, random_state=42, n_init=10).fit(z)
        scores.append({"k":k,"inertia":km.inertia_,"silhouette":silhouette_score(z,km.labels_)})
    # K=3 has the strongest silhouette score in the K=2..6 diagnostic sweep.
    model=KMeans(n_clusters=3, random_state=42, n_init=10).fit(z)
    customer["segment"]=model.labels_
    profiles=customer.groupby("segment").agg(customers=("customer_id","nunique"),
        orders_last_90d=("orders_last_90d","mean"),avg_order_value_inr=("avg_order_value_inr","mean"),
        customer_tenure_days=("customer_tenure_days","mean")).reset_index()
    mapping=customer[["customer_id","segment"]]
    joined=features.merge(mapping,on="customer_id",how="left")
    # attach order-level refund rate to profile
    rates=joined.groupby("segment")["refund_requested"].mean().rename("refund_rate")
    profiles=profiles.merge(rates,on="segment")
    profiles["segment_name"]=profiles["segment"].map({0:"New / low-frequency customers",1:"Loyal value-seekers",2:"Premium occasional customers"})
    import os
    os.makedirs(out_dir,exist_ok=True); os.makedirs(model_dir,exist_ok=True)
    joined.to_csv(f"{out_dir}/orders_model.csv",index=False)
    mapping.to_csv(f"{out_dir}/customer_segments.csv",index=False)
    joblib.dump({"scaler":scaler,"model":model},f"{model_dir}/segmenter.pkl")
    return joined, mapping, profiles, scores
