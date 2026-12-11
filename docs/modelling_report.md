# Modelling report

## Customer segments

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7000 |
| 4 | 362.4480 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

The final model uses **K=3**, which has the highest silhouette score among K=2 to K=6 while substantially reducing inertia from K=2. The three profiles separate new/low-frequency customers, loyal high-frequency value-seekers, and premium occasional customers. Segment labels are descriptive summaries of cluster averages, not permanent customer attributes.

### Segment profiles

| Segment | Business name | Customers | Mean orders / 90d | Mean AOV (INR) | Mean tenure (days) | Order refund rate |
|---|---|---|---|---|---|---|
| 0 | New / low-frequency customers | 366 | 2.2213 | 325.9481 | 60.9863 | 0.1141 |
| 1 | Loyal value-seekers | 412 | 14.0049 | 278.5850 | 704.5728 | 0.0990 |
| 2 | Premium occasional customers | 270 | 5.1222 | 740.0037 | 510.9926 | 0.1278 |

## Split and class balance

Train rows: **3200**; test rows: **800**.

| Split | No refund (0) | Refund (1) | Total |
|---|---|---|---|
| Train | 2858 | 342 | 3200 |
| Test | 715 | 85 | 800 |

Always predicting no refund gives test accuracy **0.8938**. Accuracy is misleading here because the no-refund class is the majority, so a trivial model can score well while finding none of the refund cases. Precision, recall, F1 and ROC AUC show the minority-class and ranking behaviour more usefully.

## Baseline model comparison

| Model | Test precision | Test recall | Test F1 | Test ROC AUC | Train ROC AUC | 5-fold CV ROC AUC mean | CV SD | Train–CV gap |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.2351 | 0.6941 | 0.3512 | 0.7911 | 0.7999 | 0.7605 | 0.0255 | 0.0394 |
| random_forest | 0.8095 | 0.2000 | 0.3208 | 0.7609 | 1.0000 | 0.7429 | 0.0193 | 0.2571 |
| xgboost | 0.2500 | 0.5765 | 0.3488 | 0.7711 | 0.9147 | 0.7537 | 0.0190 | 0.1610 |

Training ROC AUC minus mean cross-validated ROC AUC is shown as the train–CV gap. A materially positive gap indicates possible overfitting; small gaps suggest more stable generalisation. These comparisons use the training split for fitting and CV, not the held-out test set.

Overfitting assessment: logistic_regression gap=0.0394 (modest gap; limited overfitting signal); random_forest gap=0.2571 (substantial overfitting signal); xgboost gap=0.1610 (substantial overfitting signal).

### Logistic regression confusion matrix (test set, threshold 0.50)

| Actual \ Predicted | No refund (0) | Refund (1) |
|---|---|---|
| No refund (0) | 523 | 192 |
| Refund (1) | 26 | 59 |

## Hyperparameter tuning

Scoring metric: **roc_auc**. ROC AUC evaluates ranking across thresholds and is suitable for this imbalanced binary target. Random-forest GridSearchCV evaluated **9** combinations; XGBoost RandomizedSearchCV evaluated **10** sampled combinations (`n_iter=10`). Both used 5-fold stratified CV on the training split only.

| Search | Best CV ROC AUC | Best parameters |
|---|---|---|
| Random forest GridSearchCV | 0.7633 | {"max_depth": 8, "n_estimators": 90} |
| XGBoost RandomizedSearchCV | 0.7725 | {"colsample_bytree": 1.0, "learning_rate": 0.08, "max_depth": 2, "min_child_weight": 5, "n_estimators": 90, "reg_lambda": 3.0, "subsample": 1.0} |

### Tuned-estimator test metrics

| Tuned model | Test precision | Test recall | Test F1 | Test ROC AUC |
|---|---|---|---|---|
| random_forest_tuned | 0.3636 | 0.4235 | 0.3913 | 0.7804 |
| xgboost_tuned | 0.2335 | 0.6235 | 0.3397 | 0.7850 |

The selected champion is **xgboost_tuned**, selected by the highest mean training-fold ROC AUC among the baseline logistic regression and the two tuned estimators (not by test-set scores). The best untuned baseline saved as v1 is **logistic_regression**.

## Decision threshold and cost

False-positive cost = INR 15; false-negative cost = INR 120.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total cost (INR) |
|---|---|---|---|---|---|---|---|---|
| 0.2000 | 138 | 577 | 3 | 82 | 0.1244 | 0.9647 | 0.2204 | 9015 |
| 0.3000 | 322 | 393 | 9 | 76 | 0.1620 | 0.8941 | 0.2744 | 6975 |
| 0.4000 | 440 | 275 | 20 | 65 | 0.1912 | 0.7647 | 0.3059 | 6525 |
| 0.5000 | 541 | 174 | 32 | 53 | 0.2335 | 0.6235 | 0.3397 | 6450 |

Cheapest of the four explicitly requested test-set thresholds: **0.50** (INR 6,450). This threshold is chosen using the test set because the assignment explicitly requests this cost table on the test set; that makes it a reporting-time decision and may be optimistic. A final deployment threshold should be confirmed on a separate validation set.

## L1 versus L2 regularisation

Both models use standardised training features and the same `C=1.0` and class weighting. L2 uses `lbfgs`; L1 uses `liblinear`, which supports L1 logistic regression.

| Penalty | Solver | C | Exactly-zero coefficients |
|---|---|---|---|
| L2 | lbfgs | 1.0000 | 0 |
| L1 | liblinear | 1.0000 | 11 |

Features removed by L1 (zero coefficient): promised_eta_min, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Rain, city_Bengaluru, membership_level_Gold, distance_band_short.

## Random-forest importance

Random-forest out-of-bag score: **0.8991**.

### Top ten impurity importances

| Feature | Impurity importance |
|---|---|
| delay_ratio | 0.1158 |
| delay_min | 0.1077 |
| actual_delivery_min | 0.0927 |
| restaurant_rating | 0.0609 |
| value_per_item | 0.0492 |
| order_value_inr | 0.0467 |
| customer_tenure_days | 0.0454 |
| delivery_distance_km | 0.0449 |
| avg_order_value_inr | 0.0447 |
| promised_eta_min | 0.0428 |

### Permutation importance on test set (ROC AUC; same ten features)

| Feature | Mean importance | SD |
|---|---|---|
| delay_ratio | 0.0502 | 0.0100 |
| delay_min | 0.0260 | 0.0143 |
| actual_delivery_min | 0.0095 | 0.0076 |
| restaurant_rating | 0.0196 | 0.0108 |
| value_per_item | -0.0029 | 0.0050 |
| order_value_inr | -0.0008 | 0.0034 |
| customer_tenure_days | 0.0043 | 0.0083 |
| delivery_distance_km | -0.0121 | 0.0038 |
| avg_order_value_inr | -0.0035 | 0.0023 |
| promised_eta_min | -0.0012 | 0.0030 |

Interpretation: The strongest impurity-ranked features are plausible operational drivers only where their permutation importance is positive. These top-ranked columns have non-positive test permutation importance and may be noise or redundant: value_per_item, order_value_inr, delivery_distance_km, avg_order_value_inr, promised_eta_min.
Delay ratio, absolute delivery delay and restaurant rating are plausible operational signals because they can directly affect whether a customer requests a refund. Features with zero or negative test permutation importance (listed above) add no reliable standalone signal in this test sample and may be noise or redundant with other variables.

## City-tier fairness check

The champion is evaluated at the chosen threshold (0.50). Predicted-risk share is demographic parity; recall and precision are the requested group performance checks.

| City tier | Test n | Actual positives | Predicted risky share | Recall | Precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.2571 | 0.5672 | 0.2331 |
| Tier-2 | 166 | 18 | 0.3855 | 0.8333 | 0.2344 |

| Measure | Absolute Metro–Tier-2 gap |
|---|---|
| predicted_risky_share | 0.1284 |
| recall | 0.2662 |
| precision | 0.0012 |

Gap assessment (10 percentage-point investigation threshold): predicted_risky_share: 0.1284 (not acceptable; investigate ); recall: 0.2662 (not acceptable; investigate ); precision: 0.0012 (acceptable in this sample ).
Overall: At least one absolute group gap is 10 percentage points or larger, so it deserves investigation; given the small Tier-2 positive count, regard the estimate as unstable. Mitigation: Collect more representative Tier-2 labelled outcomes, check subgroup calibration and error causes, then consider training-time sample weighting and re-evaluate on a later stratified hold-out. Do not auto-reject refunds based on this score. The gaps are indicative only because the Tier-2 group has a limited number of positive test cases; do not interpret them as definitive evidence of equal or unequal treatment.

## Reproducibility and known limitations

Training data: `data/processed/orders_model.csv`; random state: 42; CV: 5-fold stratified; scoring: `roc_auc`. Model selection and tuning use training data only. The decision threshold is the explicitly stated exception that is selected from test-set costs. Customer segmentation statistics are computed across all cleaned orders by design in this assignment, so they are a known simplification relative to a fully leakage-isolated deployment pipeline.
