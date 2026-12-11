import joblib, pandas as pd, numpy as np, time
from pathlib import Path
from .data import clean_orders
from .features import build_features
# Automatically updated by src.train.train_models after the test-set cost table.
RISK_THRESHOLD = 0.50

def load_model(version="v2"):
    name=version if version.startswith("model_") else f"model_{version}"
    return joblib.load(f"models/{name}.pkl")

def _prepare_order(order_dict):
    df=pd.DataFrame([order_dict])
    if "order_date" in df: df["order_date"]=pd.to_datetime(df["order_date"],format="%d-%m-%Y",errors="coerce")
    # Already-clean order input may contain date as ISO string.
    if "order_date" in df and df["order_date"].isna().any():
        df["order_date"]=pd.to_datetime(order_dict["order_date"])
    if "is_high_value_order" not in df:
        df["is_high_value_order"]=False
    return build_features(df)

def _matrix(features, bundle):
    X=features.drop(columns=[c for c in ["refund_requested","order_id","customer_id","order_date"] if c in features])
    X=pd.get_dummies(X,dtype=int)
    return X.reindex(columns=bundle["columns"],fill_value=0).replace([np.inf,-np.inf],np.nan).fillna(0)

def predict_one(order_dict):
    bundle=load_model("v2")
    f=_prepare_order(order_dict)
    seg_path=Path("data/processed/customer_segments.csv")
    if seg_path.exists() and "customer_id" in f:
        mp=pd.read_csv(seg_path).set_index("customer_id")["segment"]
        f["segment"]=f["customer_id"].map(mp).fillna(-1)
    X=_matrix(f,bundle)
    return float(bundle["model"].predict_proba(X)[:,1][0])

def predict_batch(input_csv, output_csv):
    df=pd.read_csv(input_csv)
    # Match predict_one preprocessing, but load the model and segment map once.
    raw=df.copy()
    raw["order_date"]=pd.to_datetime(raw["order_date"],format="%d-%m-%Y",errors="coerce")
    if raw["order_date"].isna().any():
        raw["order_date"]=pd.to_datetime(df["order_date"],errors="coerce")
    if "is_high_value_order" not in raw: raw["is_high_value_order"]=False
    features=build_features(raw)
    seg_path=Path("data/processed/customer_segments.csv")
    if seg_path.exists():
        mp=pd.read_csv(seg_path).set_index("customer_id")["segment"]
        features["segment"]=features["customer_id"].map(mp).fillna(-1)
    bundle=load_model("v2")
    X=_matrix(features,bundle)
    probs=bundle["model"].predict_proba(X)[:,1]
    out=df.copy(); out["refund_risk_probability"]=probs
    out["risk_flag"]=out["refund_risk_probability"]>=RISK_THRESHOLD
    out.to_csv(output_csv,index=False)
    return out
