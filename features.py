import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.features import build_features_for_stock
from src.train_ml import FEATURE_COLS

FEATURES = list(FEATURE_COLS)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ML features expected by the trained LightGBM outlook models."""
    work = df.copy()
    rename_to_upper = {
        "symbol": "SYMBOL",
        "date": "DATE",
        "open": "OPEN",
        "high": "HIGH",
        "low": "LOW",
        "close": "CLOSE",
        "volume": "VOLUME",
        "prev_close": "PREV_CLOSE",
        "delivery_pct": "DELIVERY_PCT",
    }
    work = work.rename(columns={k: v for k, v in rename_to_upper.items() if k in work.columns})
    feat_df = build_features_for_stock(work)

    # Keep lowercase convenience columns alongside uppercase FEATURES
    for lower_col, upper_col in rename_to_upper.items():
        if upper_col in feat_df.columns and lower_col not in feat_df.columns:
            feat_df[lower_col] = feat_df[upper_col]
    return feat_df
