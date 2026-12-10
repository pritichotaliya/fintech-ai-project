import json
import os
import joblib

from src.data_loader import load_all_datasets
from src.features import build_all_features
from src.train_ml import _train_single_outlook


def main():
    data_path = os.path.join("data", "processed", "master_features.csv")
    if not os.path.exists(data_path):
        raw = load_all_datasets("dataset")
        df = build_all_features(raw, save_path=data_path)
    else:
        import pandas as pd
        df = pd.read_csv(data_path)
        df["DATE"] = pd.to_datetime(df["DATE"])

    bundle = _train_single_outlook(df, "TARGET_SWING_5D", "VALID_SWING_TARGET")
    joblib.dump(bundle["calibrated_model"], "model_risk.pkl")
    with open("metrics_risk.json", "w") as f:
        json.dump({
            "test_acc": bundle["unseen_accuracy"],
            "baseline_acc": bundle["benchmark_accuracy"],
            "edge_pts": bundle["edge_pts"],
            "cutoff_date": bundle["cutoff_date"],
        }, f, indent=2)
    print(f"Saved model_risk.pkl and metrics_risk.json (unseen={bundle['unseen_accuracy']}%, bench={bundle['benchmark_accuracy']}%)")


if __name__ == "__main__":
    main()
