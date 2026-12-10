import os
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score


FEATURE_COLS = [
    "RET_5D",
    "RET_20D",
    "DIST_SMA_20",
    "DIST_SMA_50",
    "MOMENTUM_14",
    "SWING_SIZE_20D",
    "ANN_VOL_20D",
    "INTRADAY_RANGE",
    "VOL_SPIKE",
    "DELIV_SPIKE",
    "ABS_RETURN",
]

FEATURE_LABELS = {
    "RET_5D": ("Last 5-day move", "typical: {med:+.1f}%", "{val:+.1f}%"),
    "RET_20D": ("Last 20-day move", "typical: {med:+.1f}%", "{val:+.1f}%"),
    "DIST_SMA_20": ("Price vs its 20-day average", "typical: {med:+.1f}%", "{val:+.1f}%"),
    "DIST_SMA_50": ("Price vs its 50-day average", "typical: {med:+.1f}%", "{val:+.1f}%"),
    "MOMENTUM_14": ("Momentum reading (0-100)", "typical: {med:.0f}", "{val:.0f}"),
    "SWING_SIZE_20D": ("Recent daily price-swing size", "typical: {med:.1f}%", "{val:.1f}%"),
    "ANN_VOL_20D": ("Annualised swing rate", "typical: {med:.1f}%", "{val:.1f}%"),
    "INTRADAY_RANGE": ("Intraday high-low range", "typical: {med:.1f}%", "{val:.1f}%"),
    "VOL_SPIKE": ("Volume vs 20-day average", "typical: {med:.1f}x", "{val:.1f}x"),
    "DELIV_SPIKE": ("Delivery % vs 20-day average", "typical: {med:.1f}x", "{val:.1f}x"),
    "ABS_RETURN": ("Latest daily move size", "typical: {med:.1f}%", "{val:.1f}%"),
}

PCT_SCALE_COLS = {
    "RET_5D", "RET_20D", "DIST_SMA_20", "DIST_SMA_50",
    "SWING_SIZE_20D", "ANN_VOL_20D", "INTRADAY_RANGE", "ABS_RETURN"
}


def _build_base_lgbm() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )


def _train_single_outlook(df: pd.DataFrame, target_col: str, valid_col: str) -> dict:
    sub = df[df[valid_col] == True].dropna(subset=FEATURE_COLS + [target_col]).sort_values("DATE").copy()

    # Hold out most recent 6 months (~126 trading days across stocks) as unseen evaluation set
    cutoff_date = sub["DATE"].max() - pd.DateOffset(months=6)
    train_df = sub[sub["DATE"] < cutoff_date].copy()
    test_df = sub[sub["DATE"] >= cutoff_date].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df[target_col].astype(int)
    X_test, y_test = test_df[FEATURE_COLS], test_df[target_col].astype(int)

    base_model = _build_base_lgbm()
    calibrated = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)

    # Fit raw estimator for fast TreeExplainer SHAP explanations
    raw_tree = _build_base_lgbm()
    raw_tree.fit(X_train, y_train)

    test_probs = calibrated.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    unseen_acc = float(accuracy_score(y_test, test_preds) * 100.0)

    # Benchmark: majority class / base-rate prediction on unseen test set
    majority_class = int(y_train.mode()[0])
    bench_acc = float((y_test == majority_class).mean() * 100.0)
    edge_pts = round(unseen_acc - bench_acc, 1)

    return {
        "calibrated_model": calibrated,
        "tree_model": raw_tree,
        "unseen_accuracy": round(unseen_acc, 1),
        "benchmark_accuracy": round(bench_acc, 1),
        "edge_pts": edge_pts,
        "cutoff_date": cutoff_date.strftime("%d-%b-%Y"),
    }


def train_all_models(data_path: str = "data/processed/master_features.csv", models_dir: str = "models") -> dict:
    df = pd.read_csv(data_path)
    df["DATE"] = pd.to_datetime(df["DATE"])

    swing_bundle = _train_single_outlook(df, "TARGET_SWING_5D", "VALID_SWING_TARGET")
    direction_bundle = _train_single_outlook(df, "TARGET_NEXT_UP", "VALID_NEXT_TARGET")

    artifacts = {
        "feature_cols": FEATURE_COLS,
        "swing": swing_bundle,
        "direction": direction_bundle,
    }

    os.makedirs(models_dir, exist_ok=True)
    out_file = os.path.join(models_dir, "stock_research_models.joblib")
    joblib.dump(artifacts, out_file)
    return artifacts


def predict_stock_outlooks(stock_df: pd.DataFrame, artifacts: dict) -> dict:
    """Predict Outlook 1 (5-day 2%+ swing) and Outlook 2 (next-day up) with top 3 SHAP 'Why:' reasons."""
    d = stock_df.sort_values("DATE").dropna(subset=FEATURE_COLS).copy()
    if d.empty:
        raise ValueError("Not enough rows after indicator calculation to generate model outlooks.")

    latest_row = d[FEATURE_COLS].iloc[[-1]]
    medians = d[FEATURE_COLS].median()

    results = {}
    for key, out_name in [("swing", "outlook_1"), ("direction", "outlook_2")]:
        bundle = artifacts[key]
        prob = float(bundle["calibrated_model"].predict_proba(latest_row)[0, 1])
        chance_pct = int(round(prob * 100.0))

        explainer = shap.TreeExplainer(bundle["tree_model"])
        shap_vals = explainer.shap_values(latest_row)
        # Handle binary list or 2D array output across SHAP versions
        if isinstance(shap_vals, list):
            sv = np.asarray(shap_vals[1])[0]
        else:
            arr = np.asarray(shap_vals)
            sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        ranked_idx = np.argsort(np.abs(sv))[::-1][:3]
        reasons = []
        for idx in ranked_idx:
            col = FEATURE_COLS[idx]
            val = float(latest_row[col].iloc[0])
            med = float(medians[col])
            impact = float(sv[idx])

            if col in PCT_SCALE_COLS:
                val_disp = val * 100.0
                med_disp = med * 100.0
            else:
                val_disp = val
                med_disp = med

            label, typ_tpl, val_tpl = FEATURE_LABELS[col]
            effect_text = "raises the chance" if impact >= 0 else "lowers the chance"
            line = (
                f"{label} is {val_tpl.format(val=val_disp)} "
                f"({typ_tpl.format(med=med_disp)}), which {effect_text}."
            )
            reasons.append(line)

        results[out_name] = {
            "chance_pct": chance_pct,
            "unseen_accuracy": bundle["unseen_accuracy"],
            "benchmark_accuracy": bundle["benchmark_accuracy"],
            "edge_pts": bundle["edge_pts"],
            "cutoff_date": bundle["cutoff_date"],
            "reasons": reasons,
        }

    return results


if __name__ == "__main__":
    trained = train_all_models()
    print("Outlook 1 (5d 2%+ swing) -> Unseen:", trained["swing"]["unseen_accuracy"],
          "% | Bench:", trained["swing"]["benchmark_accuracy"], "%")
    print("Outlook 2 (Next-day up)   -> Unseen:", trained["direction"]["unseen_accuracy"],
          "% | Bench:", trained["direction"]["benchmark_accuracy"], "%")