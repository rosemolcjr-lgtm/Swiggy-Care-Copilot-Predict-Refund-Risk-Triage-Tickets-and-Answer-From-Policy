# Data audit

Raw shape: `(4080, 21)`; exact duplicate rows: **80**.

## Missing values

|                      |   missing |
|:---------------------|----------:|
| order_id             |         0 |
| customer_id          |         0 |
| order_date           |         0 |
| order_hour           |         0 |
| city                 |         0 |
| city_tier            |         0 |
| cuisine_category     |         0 |
| membership_level     |         0 |
| payment_mode         |         0 |
| weather              |         0 |
| items_count          |         0 |
| order_value_inr      |         0 |
| delivery_distance_km |         0 |
| promised_eta_min     |         0 |
| actual_delivery_min  |         0 |
| restaurant_rating    |       169 |
| customer_age         |       195 |
| customer_tenure_days |         0 |
| orders_last_90d      |         0 |
| avg_order_value_inr  |         0 |
| refund_requested     |         0 |

## Data types

|                      | dtype   |
|:---------------------|:--------|
| order_id             | object  |
| customer_id          | object  |
| order_date           | object  |
| order_hour           | int64   |
| city                 | object  |
| city_tier            | object  |
| cuisine_category     | object  |
| membership_level     | object  |
| payment_mode         | object  |
| weather              | object  |
| items_count          | int64   |
| order_value_inr      | int64   |
| delivery_distance_km | float64 |
| promised_eta_min     | int64   |
| actual_delivery_min  | int64   |
| restaurant_rating    | float64 |
| customer_age         | float64 |
| customer_tenure_days | int64   |
| orders_last_90d      | int64   |
| avg_order_value_inr  | int64   |
| refund_requested     | int64   |

## Numeric description

|                      |   count |   unique | top          |   freq |       mean |        std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|---------:|:-------------|-------:|-----------:|-----------:|------:|-------:|------:|------:|------:|
| order_id             |    4080 |     4000 | ORD001821    |      2 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| customer_id          |    4080 |     1048 | C0056        |     17 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| order_date           |    4080 |      181 | 01-06-2026   |     38 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| order_hour           |    4080 |      nan | nan          |    nan |  17.2833   |   3.78039  |  10   |  14    |  18   |  20   |    23 |
| city                 |    4080 |       10 | Bengaluru    |    800 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| city_tier            |    4080 |        2 | Metro        |   3242 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| cuisine_category     |    4080 |        6 | North Indian |    950 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| membership_level     |    4080 |        3 | Gold         |   2261 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| payment_mode         |    4080 |        4 | UPI          |   2208 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| weather              |    4080 |        2 | Clear        |   3299 | nan        | nan        | nan   | nan    | nan   | nan   |   nan |
| items_count          |    4080 |      nan | nan          |    nan |   3.58922  |   1.58362  |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 |      nan | nan          |    nan | 397.344    | 370.4      |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |      nan | nan          |    nan |   4.13203  |   2.36874  |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |      nan | nan          |    nan |  36.5123   |   9.91718  |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |      nan | nan          |    nan |  50.9583   |  18.8397   |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |      nan | nan          |    nan |   4.08405  |   0.491884 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |      nan | nan          |    nan |  40.7977   |  13.8887   |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 |      nan | nan          |    nan | 557.574    | 293.422    |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |      nan | nan          |    nan |  10.913    |   5.77506  |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 |      nan | nan          |    nan | 370.72     | 184.174    | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |      nan | nan          |    nan |   0.106863 |   0.308977 |   0   |   0    |   0   |   0   |     1 |

Median imputation is used for restaurant rating and customer age because both are numeric; the median is robust to skew and injected high order values. Duplicate rows are removed, not orders with distinct IDs. High-value orders are flagged with 1.5×IQR and retained because they may be legitimate orders. Membership ordinal map: Basic=0, Silver=1, Gold=2; alphabetical codes would impose an arbitrary order unrelated to benefits. Distance bins: 0–2, 2–5, 5–8, 8–11, 11–15 km. One-hot categories are nominal. Scaling is fitted only in the model training pipeline; preprocessing statistics here are computed on all rows by assignment design, a known leakage simplification.
