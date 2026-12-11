# API log

Server start command: `uvicorn app:app --reload`. The request/response pairs below were executed against the in-process FastAPI TestClient so the same endpoint handlers were exercised; timings exclude network and browser latency.

## POST /predict-risk
### valid example 1 (58.39 ms)
Request:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "refund_requested": 0,
  "is_high_value_order": true
}
```
Response:
```json
{
  "risk_probability": 0.22598221898078918,
  "threshold": 0.2,
  "flag": true
}
```

### invalid missing required fields (1.90 ms)
Request:
```json
{
  "customer_id": "C0001"
}
```
Response:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "order_id"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "C0001"
      }
    }
  ]
}
```

### valid example 2 (19.93 ms)
Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "refund_requested": 0,
  "is_high_value_order": true
}
```
Response:
```json
{
  "risk_probability": 0.22598221898078918,
  "threshold": 0.2,
  "flag": true
}
```

## POST /triage
### valid late delivery (5.13 ms)
Request:
```json
{
  "text": "my order is very late and the rider has not arrived"
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.8056293460765355
}
```

### invalid empty text (1.33 ms)
Request:
```json
{
  "text": ""
}
```
Response:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### valid payment issue (3.67 ms)
Request:
```json
{
  "text": "money got debited but order was not confirmed"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9308652618923776
}
```

## POST /ask
### valid policy question (6.27 ms)
Request:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "api-log-1"
}
```
Response:
```json
{
  "answer": "P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Use the order or policy tool selected by the explicit routing rules.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "results": [
          {
            "id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "source": "P02",
            "score": 0.18892953084628736
          },
          {
            "id": "P04",
            "text": "## P04 - Food Quality Complaints\nComplaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.",
            "source": "P04",
            "score": 0.11659280700449569
          },
          {
            "id": "P03",
            "text": "## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers.",
            "source": "P03",
            "score": 0.0918415166488614
          }
        ]
      }
    }
  ],
  "category": "refund_status",
  "confidence": 0.5051406058630581
}
```

### invalid empty message (1.54 ms)
Request:
```json
{
  "message": "",
  "session_id": "api-log-invalid"
}
```
Response:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### valid order follow-up (84.66 ms)
Request:
```json
{
  "message": "My order ORD000266 was late",
  "session_id": "api-log-2"
}
```
Response:
```json
{
  "answer": "{'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} [ORDER]",
  "trace": [
    {
      "thought": "Validate the supplied order before any dependent tool.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Use the order or policy tool selected by the explicit routing rules.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Use the order or policy tool selected by the explicit routing rules.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8584114909172058,
        "risk_flag": true,
        "threshold": 0.2
      }
    },
    {
      "thought": "Use the order or policy tool selected by the explicit routing rules.",
      "action": "search_policy",
      "action_input": {
        "query": "My order ORD000266 was late"
      },
      "observation": {
        "results": [
          {
            "id": "P07",
            "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.",
            "source": "P07",
            "score": 0.15205718536895432
          },
          {
            "id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "source": "P02",
            "score": 0.13054341222182297
          },
          {
            "id": "P11",
            "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Me
```

## Batch versus real-time prediction

| Mode | Total time | Per-order time |
|---|---:|---:|
| 100 `predict_one` calls (average) | 14.219 ms per call | 14.219 ms |
| `predict_batch` over 4000 orders | 0.080 s | 0.020 ms |

`predict_one` is appropriate for an interactive customer or care-agent lookup where one order needs an immediate score. `predict_batch` is appropriate for a scheduled proactive queue that scores thousands of orders together. The batch path vectorises feature construction and performs one model call after loading the model and segment map once. A 20-row parity check confirmed `predict_batch` and `predict_one` probabilities agree within 1e-9.
