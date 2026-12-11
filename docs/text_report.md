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
      "loss": 0.023311425000429153
    },
    {
      "epoch": 40,
      "loss": 0.012814179994165897
    },
    {
      "epoch": 50,
      "loss": 0.01042068563401699
    },
    {
      "epoch": 60,
      "loss": 0.009431710466742516
    },
    {
      "epoch": 70,
      "loss": 0.00782273430377245
    },
    {
      "epoch": 80,
      "loss": 0.010034514591097832
    },
    {
      "epoch": 90,
      "loss": 0.008987652137875557
    },
    {
      "epoch": 100,
      "loss": 0.009942281059920788
    }
  ]
}
```


## Text preprocessing examples
| Original ticket | Cleaned text |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

Bag-of-Words matrix: `(900, 170)`, vocabulary `170`, zero cells `96.13%`.
TF-IDF matrix: `(900, 170)`, vocabulary `170`, zero cells `96.13%`.
Class balance: `{'refund_status': 150, 'wrong_or_missing_item': 150, 'payment_failure': 150, 'late_delivery': 150, 'app_or_account': 150, 'food_quality': 150}`.

Manual TF-IDF example: document index `0`, term `refund`. TF = `0.200000`; DF = `129`; IDF = `ln(900/DF)`; TF-IDF = `0.388516`. Top terms: `come=0.7167, promis=0.5627, account=0.5225, disappoint=0.5079, refund=0.3885`.

Porter stemming is used after stop-word removal because reducing inflected forms helps group similar care-routing terms. Examples of stemmed forms include “waiting” → “wait”, “cancelled” → “cancel”, and “payments” → “payment”.

## Misclassified test examples
| Ticket text | True category | Predicted category | Likely cause |
|---|---|---|
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Mixed complaint clauses or overlapping delivery/payment vocabulary. |
| refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Mixed complaint clauses or overlapping delivery/payment vocabulary. |
| cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Mixed complaint clauses or overlapping delivery/payment vocabulary. |
| MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | Mixed complaint clauses or overlapping delivery/payment vocabulary. |
| The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Mixed complaint clauses or overlapping delivery/payment vocabulary. |

The TF-IDF logistic-regression model is selected for routing because it achieved the higher macro-F1 in this run. The embedding MLP uses two linear layers with ReLU, dropout (0.25) and weight decay (1e-4), CrossEntropyLoss on raw logits, Adam at learning rate 0.01, and 100 epochs; training loss is recorded every 10 epochs.


**Embedding runtime note:** SentenceTransformers/MiniLM was not available in the build environment. The MLP therefore used the deterministic 384-dimensional hashing fallback from `src/embeddings.py`; install the pinned `sentence-transformers` dependency and rerun to obtain the required MiniLM embeddings. The TF-IDF classifier and its macro-F1 are unaffected.
