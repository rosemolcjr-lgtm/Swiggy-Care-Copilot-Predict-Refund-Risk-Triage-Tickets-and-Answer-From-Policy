import pandas as pd

def build_features(df):
    x = df.copy()
    x["order_month"] = x["order_date"].dt.month
    x["order_dayofweek"] = x["order_date"].dt.dayofweek
    x["is_weekend"] = x["order_dayofweek"].isin([5,6]).astype(int)
    x["delay_min"] = x["actual_delivery_min"] - x["promised_eta_min"]
    x["delay_ratio"] = x["delay_min"] / x["promised_eta_min"].clip(lower=1)
    x["value_per_item"] = x["order_value_inr"] / x["items_count"].clip(lower=1)
    x["distance_band"] = pd.cut(x["delivery_distance_km"],
        bins=[0,2,5,8,11,15], labels=["very_short","short","medium","long","very_long"],
        include_lowest=True).astype(str)
    x["membership_level_code"] = x["membership_level"].map({"Basic":0,"Silver":1,"Gold":2}).astype(int)
    cats = ["city_tier","cuisine_category","payment_mode","weather"]
    x = pd.get_dummies(x, columns=cats, prefix=cats, dtype=int)
    return x
