from pathlib import Path
import pandas as pd

def read_orders(path="data/raw/orders.csv"):
    return pd.read_csv(path)

def read_tickets(path="data/raw/tickets.csv"):
    return pd.read_csv(path)

def audit_orders(df):
    return {"shape": df.shape, "dtypes": df.dtypes.astype(str),
            "missing": df.isna().sum(), "duplicates": int(df.duplicated().sum()),
            "describe": df.describe(include="all").T}

def clean_orders(df):
    out = df.drop_duplicates().copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y", errors="raise")
    out["restaurant_rating"] = out["restaurant_rating"].fillna(out["restaurant_rating"].median())
    out["customer_age"] = out["customer_age"].fillna(out["customer_age"].median())
    q1, q3 = out["order_value_inr"].quantile([.25, .75])
    iqr = q3-q1
    out["is_high_value_order"] = ((out["order_value_inr"] < q1-1.5*iqr) |
                                  (out["order_value_inr"] > q3+1.5*iqr)).astype(bool)
    if out.isna().any().any() or out["order_id"].duplicated().any():
        raise ValueError("Cleaning acceptance check failed")
    return out.reset_index(drop=True)
