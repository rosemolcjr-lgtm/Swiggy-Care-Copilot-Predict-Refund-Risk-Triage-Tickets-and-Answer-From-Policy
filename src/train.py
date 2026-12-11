"""Train, tune and evaluate the Swiggy Care Copilot refund-risk models.

All model selection and hyperparameter tuning use only the training split and
stratified 5-fold CV. The explicitly requested threshold-cost comparison is
reported on the hold-out test set and is therefore a test-set decision.
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "refund_requested"
DROP_COLUMNS = [TARGET, "order_id", "customer_id", "order_date"]
RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = "roc_auc"
RF_GRID = {
    "n_estimators": [30, 60, 90],
    "max_depth": [None, 8, 14],
}
XGB_N_ITER = 10
METRO_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai"}


def _feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model-ready columns, excluding identifiers, date and target."""
    X = frame.drop(columns=[c for c in DROP_COLUMNS if c in frame.columns]).copy()
    X = pd.get_dummies(X, dtype=int)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    return X


def _metrics(model, X_test, y_test) -> dict:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def _markdown_table(headers, rows) -> str:
    """Small dependency-free Markdown table renderer."""
    if not rows:
        return "_No rows._"
    def cell(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|")
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def _write_report(report: dict, path: str = "docs/modelling_report.md") -> None:
    """Write all Part B results and the limits of the analysis to Markdown."""
    lines = [
        "# Modelling report",
        "",
        "## Split and class balance",
        "",
        f"Train rows: **{report['split']['train']}**; test rows: **{report['split']['test']}**.",
        "",
        _markdown_table(
            ["Split", "No refund (0)", "Refund (1)", "Total"],
            [["Train", report["split"]["train_negative"], report["split"]["train_positive"], report["split"]["train"]],
             ["Test", report["split"]["test_negative"], report["split"]["test_positive"], report["split"]["test"]]],
        ),
        "",
        f"Always predicting no refund gives test accuracy **{report['always_no_refund_accuracy']:.4f}**. Accuracy is misleading here because the no-refund class is the majority, so a trivial model can score well while finding none of the refund cases. Precision, recall, F1 and ROC AUC show the minority-class and ranking behaviour more usefully.",
        "",
        "## Baseline model comparison",
        "",
        _markdown_table(
            ["Model", "Test precision", "Test recall", "Test F1", "Test ROC AUC", "Train ROC AUC", "5-fold CV ROC AUC mean", "CV SD", "Train–CV gap"],
            [[r["model"], r["precision"], r["recall"], r["f1"], r["roc_auc"], r["train_auc"], r["cv_auc_mean"], r["cv_auc_std"], r["train_cv_gap"]] for r in report["baseline_models"]],
        ),
        "",
        "Training ROC AUC minus mean cross-validated ROC AUC is shown as the train–CV gap. A materially positive gap indicates possible overfitting; small gaps suggest more stable generalisation. These comparisons use the training split for fitting and CV, not the held-out test set.",
        "",
        "Overfitting assessment: " + "; ".join([f"{r['model']} gap={r['train_cv_gap']:.4f} (" + ("substantial overfitting signal" if r['train_cv_gap'] >= 0.10 else "modest gap; limited overfitting signal" if r['train_cv_gap'] >= 0.03 else "small gap") + ")" for r in report['baseline_models']]) + ".",
        "",
        "### Logistic regression confusion matrix (test set, threshold 0.50)",
        "",
        _markdown_table(["Actual \\ Predicted", "No refund (0)", "Refund (1)"],
                        [["No refund (0)", report["logistic_confusion_matrix"][0][0], report["logistic_confusion_matrix"][0][1]],
                         ["Refund (1)", report["logistic_confusion_matrix"][1][0], report["logistic_confusion_matrix"][1][1]]]),
        "",
        "## Hyperparameter tuning",
        "",
        f"Scoring metric: **{SCORING}**. ROC AUC evaluates ranking across thresholds and is suitable for this imbalanced binary target. Random-forest GridSearchCV evaluated **{report['tuning']['rf_combinations']}** combinations; XGBoost RandomizedSearchCV evaluated **{report['tuning']['xgb_combinations']}** sampled combinations (`n_iter={XGB_N_ITER}`). Both used 5-fold stratified CV on the training split only.",
        "",
        _markdown_table(["Search", "Best CV ROC AUC", "Best parameters"],
                        [["Random forest GridSearchCV", report["tuning"]["rf_cv_score"], json.dumps(report["tuning"]["rf_best_params"], sort_keys=True)],
                         ["XGBoost RandomizedSearchCV", report["tuning"]["xgb_cv_score"], json.dumps(report["tuning"]["xgb_best_params"], sort_keys=True)]]),
        "",
        "### Tuned-estimator test metrics",
        "",
        _markdown_table(["Tuned model", "Test precision", "Test recall", "Test F1", "Test ROC AUC"],
                        [[r["model"], r["precision"], r["recall"], r["f1"], r["roc_auc"]] for r in report["tuned_test_metrics"]]),
        "",
        f"The selected champion is **{report['champion']}**, selected by the highest mean training-fold ROC AUC among the baseline logistic regression and the two tuned estimators (not by test-set scores). The best untuned baseline saved as v1 is **{report['best_untuned_baseline']}**.",
        "",
        "## Decision threshold and cost",
        "",
        "False-positive cost = INR 15; false-negative cost = INR 120.",
        "",
        _markdown_table(["Threshold", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1", "Total cost (INR)"],
                        [[r["threshold"], r["tn"], r["fp"], r["fn"], r["tp"], r["precision"], r["recall"], r["f1"], r["cost_inr"]] for r in report["thresholds"]]),
        "",
        f"Cheapest of the four explicitly requested test-set thresholds: **{report['risk_threshold']:.2f}** (INR {report['minimum_test_cost_inr']:,}). This threshold is chosen using the test set because the assignment explicitly requests this cost table on the test set; that makes it a reporting-time decision and may be optimistic. A final deployment threshold should be confirmed on a separate validation set.",
        "",
        "## L1 versus L2 regularisation",
        "",
        "Both models use standardised training features and the same `C=1.0` and class weighting. L2 uses `lbfgs`; L1 uses `liblinear`, which supports L1 logistic regression.",
        "",
        _markdown_table(["Penalty", "Solver", "C", "Exactly-zero coefficients"],
                        [[r["penalty"], r["solver"], r["C"], r["zero_coefficients"]] for r in report["regularisation"]]),
        "",
        f"Features removed by L1 (zero coefficient): {', '.join(report['l1_zero_features']) if report['l1_zero_features'] else 'None'}.",
        "",
        "## Random-forest importance",
        "",
        f"Random-forest out-of-bag score: **{report['rf_oob_score']:.4f}**.",
        "",
        "### Top ten impurity importances",
        "",
        _markdown_table(["Feature", "Impurity importance"], [[r["feature"], r["importance"]] for r in report["rf_impurity_top10"]]),
        "",
        "### Permutation importance on test set (ROC AUC; same ten features)",
        "",
        _markdown_table(["Feature", "Mean importance", "SD"], [[r["feature"], r["importance_mean"], r["importance_std"]] for r in report["rf_permutation_top10"]]),
        "",
        f"Interpretation: {report['importance_interpretation']}",
        "Delay ratio, absolute delivery delay and restaurant rating are plausible operational signals because they can directly affect whether a customer requests a refund. Features with zero or negative test permutation importance (listed above) add no reliable standalone signal in this test sample and may be noise or redundant with other variables.",
        "",
        "## City-tier fairness check",
        "",
        f"The champion is evaluated at the chosen threshold ({report['risk_threshold']:.2f}). Predicted-risk share is demographic parity; recall and precision are the requested group performance checks.",
        "",
        _markdown_table(["City tier", "Test n", "Actual positives", "Predicted risky share", "Recall", "Precision"],
                        [[r["group"], r["n"], r["actual_positives"], r["predicted_risky_share"], r["recall"], r["precision"]] for r in report["fairness"]["groups"]]),
        "",
        _markdown_table(["Measure", "Absolute Metro–Tier-2 gap"], [[k, v] for k, v in report["fairness"]["absolute_gaps"].items()]),
        "",
        "Gap assessment (10 percentage-point investigation threshold): " + "; ".join([f"{metric}: {gap:.4f} ({'not acceptable; investigate' if gap >= 0.10 else 'acceptable in this sample'} )" for metric, gap in report['fairness']['absolute_gaps'].items()]) + ".",
        f"Overall: {report['fairness']['assessment']} Mitigation: {report['fairness']['mitigation']} The gaps are indicative only because the Tier-2 group has a limited number of positive test cases; do not interpret them as definitive evidence of equal or unequal treatment.",
        "",
        "## Reproducibility and known limitations",
        "",
        f"Training data: `data/processed/orders_model.csv`; random state: {RANDOM_STATE}; CV: {CV_FOLDS}-fold stratified; scoring: `{SCORING}`. Model selection and tuning use training data only. The decision threshold is the explicitly stated exception that is selected from test-set costs. Customer segmentation statistics are computed across all cleaned orders by design in this assignment, so they are a known simplification relative to a fully leakage-isolated deployment pipeline.",
        "",
    ]
    # Part B Task 1: include the previously computed customer-segment diagnostics.
    diagnostics_path = Path("data/processed/segment_diagnostics.json")
    profiles_path = Path("data/processed/segment_profiles.csv")
    if diagnostics_path.exists() and profiles_path.exists():
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        profiles = pd.read_csv(profiles_path)
        segment_block = [
            "## Customer segments", "",
            _markdown_table(["K", "Inertia", "Silhouette"],
                            [[r["k"], r["inertia"], r["silhouette"]] for r in diagnostics]),
            "",
            "The final model uses **K=3**, which has the highest silhouette score among K=2 to K=6 while substantially reducing inertia from K=2. The three profiles separate new/low-frequency customers, loyal high-frequency value-seekers, and premium occasional customers. Segment labels are descriptive summaries of cluster averages, not permanent customer attributes.",
            "",
            "### Segment profiles", "",
            _markdown_table(["Segment", "Business name", "Customers", "Mean orders / 90d", "Mean AOV (INR)", "Mean tenure (days)", "Order refund rate"],
                            [[int(r.segment), r.segment_name, int(r.customers), r.orders_last_90d,
                              r.avg_order_value_inr, r.customer_tenure_days, r.refund_rate]
                             for r in profiles.itertuples()]),
            "",
        ]
        lines = lines[:2] + segment_block + lines[2:]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def train_models(path: str = "data/processed/orders_model.csv") -> dict:
    """Fit baselines, run both hyperparameter searches, report and serialize models."""
    from xgboost import XGBClassifier  # Required dependency for Part B.

    df = pd.read_csv(path)
    if TARGET not in df:
        raise ValueError(f"Training data must contain target column {TARGET!r}")
    if "city" not in df:
        raise ValueError("Training data must contain city to evaluate Metro vs Tier-2 fairness")

    X = _feature_matrix(df)
    y = df[TARGET].astype(int)
    city_tier = np.where(df["city"].isin(METRO_CITIES), "Metro", "Tier-2")
    X_train, X_test, y_train, y_test, _, group_test = train_test_split(
        X, y, city_tier, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    positive_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    logistic = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                                     max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    random_forest = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced_subsample", oob_score=True, n_jobs=2,
        random_state=RANDOM_STATE,
    )
    xgb = XGBClassifier(
        n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.85,
        colsample_bytree=0.85, min_child_weight=1, reg_lambda=1.0,
        scale_pos_weight=positive_weight, eval_metric="logloss",
        tree_method="hist", random_state=RANDOM_STATE, n_jobs=2,
    )
    baselines = {
        "logistic_regression": logistic,
        "random_forest": random_forest,
        "xgboost": xgb,
    }

    baseline_rows = []
    fitted_baselines = {}
    for name, estimator in baselines.items():
        print(f"[Part B] Fitting baseline: {name}", flush=True)
        estimator.fit(X_train, y_train)
        fitted_baselines[name] = estimator
        scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
        row = {
            "model": name,
            **_metrics(estimator, X_test, y_test),
            "train_auc": float(roc_auc_score(y_train, estimator.predict_proba(X_train)[:, 1])),
            "cv_auc_mean": float(scores.mean()),
            "cv_auc_std": float(scores.std()),
        }
        row["train_cv_gap"] = row["train_auc"] - row["cv_auc_mean"]
        baseline_rows.append(row)

    # Task 5: RF grid has two hyperparameters, each with three values (9 total).
    print("[Part B] Running RandomForest GridSearchCV (9 combinations x 5 folds)", flush=True)
    rf_search = GridSearchCV(
        estimator=RandomForestClassifier(
            min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample",
            oob_score=True, n_jobs=2, random_state=RANDOM_STATE,
        ),
        param_grid=RF_GRID,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=True,
    )
    rf_search.fit(X_train, y_train)

    # Task 5: reproducible, fixed-size random search for XGBoost.
    xgb_search_space = {
        "n_estimators": [60, 90, 120],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05, 0.08],
        "min_child_weight": [1, 3, 5],
        "subsample": [0.80, 1.00],
        "colsample_bytree": [0.80, 1.00],
        "reg_lambda": [1.0, 3.0, 5.0],
    }
    print(f"[Part B] Running XGBoost RandomizedSearchCV (n_iter={XGB_N_ITER}, 5 folds)", flush=True)
    xgb_search = RandomizedSearchCV(
        estimator=XGBClassifier(
            scale_pos_weight=positive_weight, eval_metric="logloss", tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=2,
        ),
        param_distributions=xgb_search_space,
        n_iter=XGB_N_ITER,
        scoring=SCORING,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        return_train_score=True,
    )
    xgb_search.fit(X_train, y_train)

    tuned_candidates = [
        {"name": "logistic_regression_baseline", "model": fitted_baselines["logistic_regression"],
         "cv_auc_mean": next(r["cv_auc_mean"] for r in baseline_rows if r["model"] == "logistic_regression")},
        {"name": "random_forest_tuned", "model": rf_search.best_estimator_, "cv_auc_mean": float(rf_search.best_score_)},
        {"name": "xgboost_tuned", "model": xgb_search.best_estimator_, "cv_auc_mean": float(xgb_search.best_score_)},
    ]
    champion_candidate = max(tuned_candidates, key=lambda item: item["cv_auc_mean"])
    champion_name = champion_candidate["name"]
    champion = champion_candidate["model"]
    # v1 is the best of the three untuned baselines by training-CV ROC AUC.
    best_untuned_row = max(baseline_rows, key=lambda row: row["cv_auc_mean"])
    best_untuned_name = best_untuned_row["model"]
    best_untuned = fitted_baselines[best_untuned_name]

    tuned_test_metrics = []
    for name, estimator in [("random_forest_tuned", rf_search.best_estimator_),
                            ("xgboost_tuned", xgb_search.best_estimator_)]:
        tuned_test_metrics.append({"model": name, **_metrics(estimator, X_test, y_test)})

    # Task 3: logistic-regression confusion matrix and no-refund baseline.
    lr_pred = fitted_baselines["logistic_regression"].predict(X_test)
    lr_cm = confusion_matrix(y_test, lr_pred, labels=[0, 1]).tolist()
    no_refund_accuracy = float(accuracy_score(y_test, np.zeros(len(y_test), dtype=int)))

    # Task 6: thresholds and cost are explicitly calculated on the hold-out test set.
    champion_probabilities = champion.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for threshold in (0.2, 0.3, 0.4, 0.5):
        pred = (champion_probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        threshold_rows.append({
            "threshold": threshold, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "cost_inr": int(fp * 15 + fn * 120),
        })
    # Stable tie-break: prefer the lower threshold when costs tie.
    best_threshold_row = min(threshold_rows, key=lambda row: (row["cost_inr"], row["threshold"]))
    risk_threshold = float(best_threshold_row["threshold"])

    # Task 7: same training split, same C, class weights and standardisation.
    print("[Part B] Comparing L1 and L2 logistic regression", flush=True)
    l2 = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2500,
                                     class_weight="balanced", random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    l1 = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, penalty="l1", solver="liblinear", max_iter=2500,
                                     class_weight="balanced", random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    feature_names = list(X_train.columns)
    l2_coef = l2.named_steps["model"].coef_.ravel()
    l1_coef = l1.named_steps["model"].coef_.ravel()
    l1_zero_features = [feature_names[i] for i, value in enumerate(l1_coef) if value == 0.0]
    regularisation = [
        {"penalty": "L2", "solver": "lbfgs", "C": 1.0, "zero_coefficients": int(np.sum(l2_coef == 0.0))},
        {"penalty": "L1", "solver": "liblinear", "C": 1.0, "zero_coefficients": int(np.sum(l1_coef == 0.0))},
    ]

    # Random-forest feature importance and ROC-AUC permutation importance for
    # exactly the same ten features. Permutation is for reporting, not selection.
    print("[Part B] Computing Random Forest feature importances and permutation importance", flush=True)
    rf_fit = fitted_baselines["random_forest"]
    rf_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_fit.feature_importances_,
    }).sort_values("importance", ascending=False)
    rf_top10 = rf_imp.head(10).copy()
    perm = permutation_importance(
        rf_fit, X_test, y_test, scoring="roc_auc", n_repeats=5,
        random_state=RANDOM_STATE, n_jobs=1,
    )
    perm_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    })
    perm_top10 = rf_top10[["feature"]].merge(perm_df, on="feature", how="left")
    no_signal = perm_top10.loc[perm_top10["importance_mean"] <= 0, "feature"].tolist()
    importance_interpretation = (
        "The strongest impurity-ranked features are plausible operational drivers only where their permutation importance is positive. "
        + ("These top-ranked columns have non-positive test permutation importance and may be noise or redundant: " + ", ".join(no_signal) + "."
           if no_signal else "All ten impurity-ranked features have positive mean test permutation importance, though correlated predictors can share or dilute importance.")
    )

    # Task 8: reconstruct city tier from the generator's metro-city definition.
    groups = pd.Series(group_test, index=y_test.index, name="city_tier")
    fair_rows = []
    for group in ("Metro", "Tier-2"):
        mask = groups.to_numpy() == group
        actual = y_test.to_numpy()[mask]
        pred = (champion_probabilities[mask] >= risk_threshold).astype(int)
        fair_rows.append({
            "group": group,
            "n": int(mask.sum()),
            "actual_positives": int(actual.sum()),
            "predicted_risky_share": float(pred.mean()) if len(pred) else 0.0,
            "recall": float(recall_score(actual, pred, zero_division=0)) if len(actual) else 0.0,
            "precision": float(precision_score(actual, pred, zero_division=0)) if len(actual) else 0.0,
        })
    fair_lookup = {row["group"]: row for row in fair_rows}
    fairness_gaps = {}
    for metric in ("predicted_risky_share", "recall", "precision"):
        fairness_gaps[metric] = abs(fair_lookup["Metro"][metric] - fair_lookup["Tier-2"][metric])
    large_gap = any(value >= 0.10 for value in fairness_gaps.values())
    fairness_assessment = (
        "At least one absolute group gap is 10 percentage points or larger, so it deserves investigation; given the small Tier-2 positive count, regard the estimate as unstable."
        if large_gap else
        "All measured absolute group gaps are below 10 percentage points in this test sample; this is not proof of fairness, particularly with limited Tier-2 positive support."
    )
    fairness_mitigation = (
        "Collect more representative Tier-2 labelled outcomes, check subgroup calibration and error causes, then consider training-time sample weighting and re-evaluate on a later stratified hold-out. Do not auto-reject refunds based on this score."
    )

    # Persist artifacts and ensure prediction/API threshold uses the selected value.
    Path("models").mkdir(exist_ok=True)
    Path("docs").mkdir(exist_ok=True)
    v1_metrics = _metrics(best_untuned, X_test, y_test)
    v2_metrics = _metrics(champion, X_test, y_test)
    joblib.dump({"model": best_untuned, "columns": list(X.columns), "model_name": best_untuned_name},
                "models/model_v1.pkl")
    joblib.dump({"model": champion, "columns": list(X.columns), "threshold": risk_threshold,
                 "champion": champion_name}, "models/model_v2.pkl")
    predict_source = Path("src/predict.py")
    if predict_source.exists():
        source_text = predict_source.read_text(encoding="utf-8")
        source_text, replacements = __import__("re").subn(
            r"(?m)^RISK_THRESHOLD\s*=\s*[0-9.]+$",
            f"RISK_THRESHOLD = {risk_threshold:.2f}",
            source_text,
            count=1,
        )
        if replacements:
            predict_source.write_text(source_text, encoding="utf-8")

    report = {
        "training_data": path,
        "random_state": RANDOM_STATE,
        "scoring": SCORING,
        "split": {
            "train": int(len(X_train)), "test": int(len(X_test)),
            "train_negative": int((y_train == 0).sum()), "train_positive": int((y_train == 1).sum()),
            "test_negative": int((y_test == 0).sum()), "test_positive": int((y_test == 1).sum()),
        },
        "always_no_refund_accuracy": no_refund_accuracy,
        "baseline_models": baseline_rows,
        "logistic_confusion_matrix": lr_cm,
        "tuning": {
            "rf_combinations": int(np.prod([len(v) for v in RF_GRID.values()])),
            "rf_best_params": rf_search.best_params_,
            "rf_cv_score": float(rf_search.best_score_),
            "xgb_combinations": XGB_N_ITER,
            "xgb_best_params": xgb_search.best_params_,
            "xgb_cv_score": float(xgb_search.best_score_),
        },
        "tuned_test_metrics": tuned_test_metrics,
        "champion": champion_name,
        "champion_cv_auc": float(champion_candidate["cv_auc_mean"]),
        "best_untuned_baseline": best_untuned_name,
        "v1_test_metrics": v1_metrics,
        "v2_test_metrics": v2_metrics,
        "thresholds": threshold_rows,
        "risk_threshold": risk_threshold,
        "minimum_test_cost_inr": int(best_threshold_row["cost_inr"]),
        "regularisation": regularisation,
        "l1_zero_features": l1_zero_features,
        "rf_oob_score": float(rf_fit.oob_score_),
        "rf_impurity_top10": [{"feature": str(r.feature), "importance": float(r.importance)} for r in rf_top10.itertuples()],
        "rf_permutation_top10": [{"feature": str(r.feature), "importance_mean": float(r.importance_mean),
                                   "importance_std": float(r.importance_std)} for r in perm_top10.itertuples()],
        "importance_interpretation": importance_interpretation,
        "fairness": {
            "groups": fair_rows,
            "absolute_gaps": fairness_gaps,
            "assessment": fairness_assessment,
            "mitigation": fairness_mitigation,
        },
        "date": date.today().isoformat(),
    }
    Path("models/training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_report(report)

    # Update the model registry with the actual fitted-model metrics.
    baseline_parameters = {
        "logistic_regression": "C=1.0; L2; lbfgs; class_weight=balanced",
        "random_forest": "n_estimators=100; min_samples_leaf=2; max_features=sqrt; balanced_subsample",
        "xgboost": "n_estimators=180; max_depth=3; learning_rate=0.05; scale_pos_weight=train ratio",
    }
    if champion_name == "random_forest_tuned":
        champion_parameters = json.dumps(rf_search.best_params_, sort_keys=True)
    elif champion_name == "xgboost_tuned":
        champion_parameters = json.dumps(xgb_search.best_params_, sort_keys=True)
    else:
        champion_parameters = baseline_parameters[champion_name]
    registry = [
        "# Model registry", "",
        "| Version | File | Training data | Model type | Key parameters | Test ROC AUC | Test F1 | Date |",
        "|---|---|---|---|---|---:|---:|---|",
        f"| v1 | `model_v1.pkl` | `{path}` | {best_untuned_name} | {baseline_parameters[best_untuned_name]} | {v1_metrics['roc_auc']:.4f} | {v1_metrics['f1']:.4f} | {report['date']} |",
        f"| v2 | `model_v2.pkl` | `{path}` | {champion_name} | {champion_parameters}; threshold={risk_threshold:.2f} | {v2_metrics['roc_auc']:.4f} | {v2_metrics['f1']:.4f} | {report['date']} |",
        "",
    ]
    Path("models/model_registry.md").write_text("\n".join(registry), encoding="utf-8")

    print("[Part B] Training and reporting complete.", flush=True)
    print(f"Champion: {champion_name} | CV ROC AUC: {report['champion_cv_auc']:.4f} | RISK_THRESHOLD: {risk_threshold:.2f}", flush=True)
    print(f"Model v1: {best_untuned_name} | Model v2: {champion_name}", flush=True)
    return report


if __name__ == "__main__":
    result = train_models()
    print(json.dumps({"champion": result["champion"], "risk_threshold": result["risk_threshold"]}, indent=2))
