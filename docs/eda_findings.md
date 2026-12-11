# EDA findings

- **order_value_inr** five-number summary: 0.0=95.000, 0.25=245.000, 0.5=311.000, 0.75=429.000, 1.0=8874.000; IQR outliers=410.
- **delivery_distance_km** five-number summary: 0.0=0.400, 0.25=2.400, 0.5=3.700, 0.75=5.400, 1.0=14.000; IQR outliers=105.
- **actual_delivery_min** five-number summary: 0.0=13.000, 0.25=39.000, 0.5=49.000, 0.75=59.000, 1.0=290.000; IQR outliers=105.
- **restaurant_rating** five-number summary: 0.0=2.500, 0.25=3.800, 0.5=4.100, 0.75=4.400, 1.0=5.000; IQR outliers=23.

## Numeric correlation with refund_requested

|                      |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |    0.332252   |
| restaurant_rating    |   -0.11998    |
| order_hour           |    0.0783685  |
| items_count          |    0.0503297  |
| avg_order_value_inr  |    0.0366162  |
| orders_last_90d      |   -0.0364091  |
| customer_tenure_days |   -0.0175184  |
| delivery_distance_km |    0.0160576  |
| promised_eta_min     |    0.0143241  |
| customer_age         |   -0.00721043 |
| order_value_inr      |    0.0031691  |

## Refund rates

### city_tier

| city_tier   |   count |     mean |
|:------------|--------:|---------:|
| Metro       |    3183 | 0.100534 |
| Tier-2      |     817 | 0.130967 |

### payment_mode

| payment_mode     |   count |     mean |
|:-----------------|--------:|---------:|
| Card             |     743 | 0.107672 |
| Cash on Delivery |     694 | 0.121037 |
| UPI              |    2157 | 0.100603 |
| Wallet           |     406 | 0.1133   |

### weather

| weather   |   count |      mean |
|:----------|--------:|----------:|
| Clear     |    3230 | 0.0972136 |
| Rain      |     770 | 0.146753  |

Order value is expected to be the most right-skewed due to the injected extreme values.