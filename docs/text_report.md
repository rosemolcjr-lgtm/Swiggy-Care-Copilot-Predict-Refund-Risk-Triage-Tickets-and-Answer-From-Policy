# Ticket text report

## TF-IDF logistic regression

```json
{
  "app_or_account": {
    "precision": 0.9333333333333333,
    "recall": 0.9333333333333333,
    "f1-score": 0.9333333333333333,
    "support": 30.0
  },
  "food_quality": {
    "precision": 1.0,
    "recall": 0.9666666666666667,
    "f1-score": 0.9830508474576272,
    "support": 30.0
  },
  "late_delivery": {
    "precision": 0.9354838709677419,
    "recall": 0.9666666666666667,
    "f1-score": 0.9508196721311475,
    "support": 30.0
  },
  "payment_failure": {
    "precision": 0.9375,
    "recall": 1.0,
    "f1-score": 0.967741935483871,
    "support": 30.0
  },
  "refund_status": {
    "precision": 0.9642857142857143,
    "recall": 0.9,
    "f1-score": 0.9310344827586207,
    "support": 30.0
  },
  "wrong_or_missing_item": {
    "precision": 0.9666666666666667,
    "recall": 0.9666666666666667,
    "f1-score": 0.9666666666666667,
    "support": 30.0
  },
  "accuracy": 0.9555555555555556,
  "macro avg": {
    "precision": 0.9562115975422426,
    "recall": 0.9555555555555556,
    "f1-score": 0.9554411563052111,
    "support": 180.0
  },
  "weighted avg": {
    "precision": 0.9562115975422428,
    "recall": 0.9555555555555556,
    "f1-score": 0.955441156305211,
    "support": 180.0
  }
}
```

## Sentence embedding MLP

```json
{
  "report": {
    "app_or_account": {
      "precision": 0.9333333333333333,
      "recall": 0.9333333333333333,
      "f1-score": 0.9333333333333333,
      "support": 30.0
    },
    "food_quality": {
      "precision": 0.9666666666666667,
      "recall": 0.9666666666666667,
      "f1-score": 0.9666666666666667,
      "support": 30.0
    },
    "late_delivery": {
      "precision": 0.9655172413793104,
      "recall": 0.9333333333333333,
      "f1-score": 0.9491525423728814,
      "support": 30.0
    },
    "payment_failure": {
      "precision": 0.9666666666666667,
      "recall": 0.9666666666666667,
      "f1-score": 0.9666666666666667,
      "support": 30.0
    },
    "refund_status": {
      "precision": 0.90625,
      "recall": 0.9666666666666667,
      "f1-score": 0.9354838709677419,
      "support": 30.0
    },
    "wrong_or_missing_item": {
      "precision": 0.9655172413793104,
      "recall": 0.9333333333333333,
      "f1-score": 0.9491525423728814,
      "support": 30.0
    },
    "accuracy": 0.95,
    "macro avg": {
      "precision": 0.9506585249042145,
      "recall": 0.9500000000000001,
      "f1-score": 0.9500759370633619,
      "support": 180.0
    },
    "weighted avg": {
      "precision": 0.9506585249042144,
      "recall": 0.95,
      "f1-score": 0.9500759370633618,
      "support": 180.0
    }
  },
  "confusion_matrix": [
    [
      28,
      0,
      1,
      1,
      0,
      0
    ],
    [
      0,
      29,
      0,
      0,
      1,
      0
    ],
    [
      1,
      0,
      28,
      0,
      0,
      1
    ],
    [
      0,
      0,
      0,
      29,
      1,
      0
    ],
    [
      1,
      0,
      0,
      0,
      29,
      0
    ],
    [
      0,
      1,
      0,
      0,
      1,
      28
    ]
  ],
  "losses": [
    {
      "epoch": 10,
      "loss": 0.6347825527191162
    },
    {
      "epoch": 20,
      "loss": 0.0674869567155838
    },
    {
      "epoch": 30,
      "loss": 0.023311426863074303
    },
    {
      "epoch": 40,
      "loss": 0.012814177200198174
    },
    {
      "epoch": 50,
      "loss": 0.01042068749666214
    },
    {
      "epoch": 60,
      "loss": 0.00943171139806509
    },
    {
      "epoch": 70,
      "loss": 0.00782273430377245
    },
    {
      "epoch": 80,
      "loss": 0.010034515522420406
    },
    {
      "epoch": 90,
      "loss": 0.00898765679448843
    },
    {
      "epoch": 100,
      "loss": 0.009942281059920788
    }
  ],
  "embedding_backend": "hashing",
  "embedding_dimension": 384,
  "learning_rate": 0.01,
  "epochs": 100,
  "regularization": "dropout=0.25 and weight_decay=1e-4"
}
```
