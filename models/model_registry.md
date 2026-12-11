# Model registry

| Version | File | Training data | Model type | Key parameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | logistic_regression | C=1.0; L2; lbfgs; class_weight=balanced | 0.7911 | 0.3512 | 2026-12-11 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | xgboost_tuned | {"colsample_bytree": 1.0, "learning_rate": 0.08, "max_depth": 2, "min_child_weight": 5, "n_estimators": 90, "reg_lambda": 3.0, "subsample": 1.0}; threshold=0.50 | 0.7850 | 0.3397 | 2026-12-11 |
