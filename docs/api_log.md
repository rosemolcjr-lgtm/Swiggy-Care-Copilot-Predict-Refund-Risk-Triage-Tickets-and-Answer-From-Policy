# API log

Server start command: `python -m uvicorn app:app --reload`. Requests below were sent to the running local server at `http://127.0.0.1:8000`; elapsed times were measured around each HTTP request with `time.perf_counter()` and include local HTTP overhead.

Health check: `{"status": "ok", "model_version": "v2"}`

## POST /predict-risk

### 1. valid order 1 (HTTP 200; 320.50 ms)
Request:
```json
{
  "customer_id": "C0878",
  "order_id": "ORD001627",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864.0,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766.0,
  "is_high_value_order": true
}
```
Response:
```json
{
  "risk_probability": 0.7498786449432373,
  "threshold": 0.5,
  "flag": true
}
```

### 2. valid order 2 (HTTP 200; 82.65 ms)
Request:
```json
{
  "customer_id": "C0788",
  "order_id": "ORD001259",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276.0,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337.0,
  "is_high_value_order": false
}
```
Response:
```json
{
  "risk_probability": 0.24300363659858704,
  "threshold": 0.5,
  "flag": false
}
```

### 3. invalid missing required fields (HTTP 422; 21.02 ms)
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

## POST /triage

### 1. valid late-delivery ticket (HTTP 200; 596.39 ms)
Request:
```json
{
  "text": "My order is very late and has not arrived."
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.7956154396989745
}
```

### 2. valid payment ticket (HTTP 200; 9.52 ms)
Request:
```json
{
  "text": "Money got debited but my order was not confirmed."
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9290692936652268
}
```

### 3. invalid empty text (HTTP 422; 2.49 ms)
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

## POST /ask

### 1. valid UPI policy question (HTTP 200; 15216.77 ms)
Request:
```json
{
  "message": "How long does a UPI refund take after approval?",
  "session_id": "api-evidence-policy"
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
        "query": "How long does a UPI refund take after approval?"
      },
      "observation": {
        "results": [
          {
            "id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "source": "P02",
            "score": 0.6949825916500469
          },
          {
            "id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "source": "P05",
            "score": 0.382941284679223
          },
          {
            "id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "source": "P01",
            "score": 0.3801620054800173
          }
        ]
      }
    }
  ],
  "category": "refund_status",
  "confidence": 0.48226890664873606
}
```

### 2. valid order follow-up (HTTP 200; 245.84 ms)
Request:
```json
{
  "message": "My order ORD000266 was late",
  "session_id": "api-evidence-order"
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
        "risk_probability": 0.94338059425354,
        "risk_flag": true,
        "threshold": 0.5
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
            "id": "P03",
            "text": "## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers.",
            "source": "P03",
            "score": 0.4848523078081159
          },
          {
            "id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "source": "P01",
            "score": 0.4286405777978927
          },
          {
            "id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "source": "P05",
            "score": 0.4089080870264943
          }
        ]
      }
    }
  ],
  "category": "late_delivery",
  "confidence": 0.44287493478365886
}
```

### 3. invalid empty message (HTTP 422; 3.91 ms)
Request:
```json
{
  "message": "",
  "session_id": "api-evidence-invalid"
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

## Batch versus real-time prediction

| Mode | Calls/orders | Total time | Per-order time |
|---|---:|---:|---:|
| `predict_one` repeated on one order | 100 calls | 6.6810 s | 66.810 ms/call |
| `predict_batch` over the cleaned dataset | 4000 orders | 0.1595 s | 0.0399 ms/order |

20-row parity check: **PASS**; maximum absolute probability difference = `0` (required tolerance: `1e-9`).

Use `predict_one` for a live care interaction when one order needs an immediate risk score. Use `predict_batch` for a nightly or scheduled proactive review where thousands of orders can be scored together efficiently. Batch processing avoids repeated model and feature-preparation overhead for each record.

Note: These timings are from this local machine and are environment-specific; they are not cloud or production latency measurements.
## API Verification Summary

| Endpoint | Successful Tests | Validation Tests |
|---|---:|---:|
| /predict-risk | 2 | 1 |
| /triage | 2 | 1 |
| /ask | 2 | 1 |

All recorded successful endpoint requests returned HTTP 200.
All recorded invalid-input requests returned HTTP 422.

Health check: PASS
Batch prediction parity: PASS