# Modelling report

```json
{
  "rows": [
    {
      "model": "logistic_regression",
      "precision": 0.2350597609561753,
      "recall": 0.6941176470588235,
      "f1": 0.35119047619047616,
      "roc_auc": 0.7910983134512546,
      "cv_auc_mean": 0.7604558499162797,
      "cv_auc_std": 0.025488294939216363
    },
    {
      "model": "random_forest",
      "precision": 0.8571428571428571,
      "recall": 0.21176470588235294,
      "f1": 0.33962264150943394,
      "roc_auc": 0.7530728095433978,
      "cv_auc_mean": 0.7467674620719712,
      "cv_auc_std": 0.015360663419399494
    },
    {
      "model": "xgboost",
      "precision": 0.8260869565217391,
      "recall": 0.2235294117647059,
      "f1": 0.35185185185185186,
      "roc_auc": 0.773558206499383,
      "cv_auc_mean": 0.761966526284074,
      "cv_auc_std": 0.024337241838312623
    }
  ],
  "thresholds": [
    {
      "threshold": 0.2,
      "tn": 641,
      "fp": 74,
      "fn": 47,
      "tp": 38,
      "precision": 0.3392857142857143,
      "recall": 0.4470588235294118,
      "f1": 0.38578680203045684,
      "cost_inr": 6750
    },
    {
      "threshold": 0.3,
      "tn": 687,
      "fp": 28,
      "fn": 55,
      "tp": 30,
      "precision": 0.5172413793103449,
      "recall": 0.35294117647058826,
      "f1": 0.4195804195804196,
      "cost_inr": 7020
    },
    {
      "threshold": 0.4,
      "tn": 707,
      "fp": 8,
      "fn": 62,
      "tp": 23,
      "precision": 0.7419354838709677,
      "recall": 0.27058823529411763,
      "f1": 0.39655172413793105,
      "cost_inr": 7560
    },
    {
      "threshold": 0.5,
      "tn": 711,
      "fp": 4,
      "fn": 66,
      "tp": 19,
      "precision": 0.8260869565217391,
      "recall": 0.2235294117647059,
      "f1": 0.35185185185185186,
      "cost_inr": 7980
    }
  ],
  "threshold": 0.2,
  "champion": "xgboost",
  "split": {
    "train": 3200,
    "test": 800,
    "train_positive": 342,
    "test_positive": 85
  },
  "grid_best_params": {
    "max_depth": 8,
    "n_estimators": 350
  },
  "grid_best_score": 0.7606161478935944
}
```


## Customer segment diagnostics

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 1473.634 | 0.5337 |
| 3 | 465.906 | 0.7000 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.233 | 0.5777 |
| 6 | 260.350 | 0.4919 |

## Segment profiles

|   segment |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate | segment_name                  |
|----------:|------------:|------------------:|----------------------:|-----------------------:|--------------:|:------------------------------|
|         0 |         366 |           2.22131 |               325.948 |                60.9863 |     0.114074  | New / low-frequency customers |
|         1 |         412 |          14.0049  |               278.585 |               704.573  |     0.0990403 | Loyal value-seekers           |
|         2 |         270 |           5.12222 |               740.004 |               510.993  |     0.127778  | Premium occasional customers  |

K=3 is selected because it has the highest silhouette score in the tested range while substantially reducing inertia from K=2. The profiles separate low-frequency/new customers, frequent lower-AOV loyal customers, and occasional higher-AOV customers.
