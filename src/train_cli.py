"""Command-line entry point for the Part B modelling workflow."""
import json
from .train import train_models

if __name__ == "__main__":
    report = train_models()
    print(json.dumps({
        "champion": report["champion"],
        "champion_cv_auc": report["champion_cv_auc"],
        "risk_threshold": report["risk_threshold"],
        "model_v1": report["best_untuned_baseline"],
    }, indent=2))
