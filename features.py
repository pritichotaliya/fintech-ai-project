import os
import numpy as np
import pandas as pd
from src.data_loader import load_all_datasets


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _ensure_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    g = df.copy()
    g.columns = [str(c).strip().upper().replace("\n", " ") for c in g.columns]

    alias_map = {
        "PREV. CLOSE": "PREV_CLOSE",
        "PREVIOUS CLOSE": "PREV_CLOSE",
        "PREV CLOSE": "PREV_CLOSE",
        "CLOSE PRICE": "CLOSE",
        "HIGH PRICE": "HIGH",
        "LOW PRICE": "LOW",
        "OPEN PRICE": "OPEN",
        "TOTAL TRADED QUANTITY": "VOLUME",
        "TOTTRDQTY": "VOLUME",
        "DELIVERY %": "DELIVERY_PCT",
        "DELIV. %": "DELIVERY_PCT",
        "% DLY QT TO TRADED QTY": "DELIVERY_PCT",
    }
    for old_name, new_name in alias_map.items():
        if old_name in g.columns and new_name not in g.columns:
            g[new_name] = g[old_name]

    for num_col in ["OPEN", "HIGH", "LOW", "PREV_CLOSE", "CLOSE", "VOLUME", "DELIVERY_PCT"]:
        if num_col in g.columns:
            g[num_col] = pd.to_numeric(
                g[num_col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan}),
                errors="coerce",
            )

    if "CLOSE" not in g.columns and "LTP" in g.columns:
        g["CLOSE"] = pd.to_numeric(g["LTP"], errors="coerce")

    if "HIGH" not in g.columns:
        g["HIGH"] = g["CLOSE"]
    if "LOW" not in g.columns:
        g["LOW"] = g["CLOSE"]
    if "OPEN" not in g.columns:
        g["OPEN"] = g["CLOSE"]
    if "VOLUME" not in g.columns:
        g["VOLUME"] = 0.0

    g = g.sort_values("DATE").reset_index(drop=True)
    if "PREV_CLOSE" not in g.columns:
        g["PREV_CLOSE"] = g["CLOSE"].shift(1)
    else:
        g["PREV_CLOSE"] = g["PREV_CLOSE"].fillna(g["CLOSE"].shift(1))

    return g


def build_features_for_stock(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact indicators and targets matching the Stock Research Assistant spec."""
    g = _ensure_standard_columns(df)

    g["DAILY_RETURN"] = g["CLOSE"].pct_change()
    g["ABS_RETURN"] = g["DAILY_RETURN"].abs()
    g["RET_5D"] = g["CLOSE"].pct_change(5)
    g["RET_20D"] = g["CLOSE"].pct_change(20)

    g["SMA_20"] = g["CLOSE"].rolling(20).mean()
    g["SMA_50"] = g["CLOSE"].rolling(50).mean()
    g["DIST_SMA_20"] = (g["CLOSE"] - g["SMA_20"]) / (g["SMA_20"] + 1e-9)
    g["DIST_SMA_50"] = (g["CLOSE"] - g["SMA_50"]) / (g["SMA_50"] + 1e-9)

    g["MOMENTUM_14"] = compute_rsi(g["CLOSE"], 14)
    g["SWING_SIZE_20D"] = g["ABS_RETURN"].rolling(20).mean()
    g["ANN_VOL_20D"] = g["DAILY_RETURN"].rolling(20).std() * np.sqrt(250)

    denom_prev = g["PREV_CLOSE"].replace(0, np.nan)
    g["INTRADAY_RANGE"] = ((g["HIGH"] - g["LOW"]) / denom_prev).fillna(0.0)
    g["VOL_MA_20"] = g["VOLUME"].rolling(20).mean()
    g["VOL_SPIKE"] = np.where(g["VOL_MA_20"] > 0, g["VOLUME"] / (g["VOL_MA_20"] + 1e-9), 0.0)

    if "DELIVERY_PCT" in g.columns:
        med_deliv = g["DELIVERY_PCT"].median()
        g["DELIVERY_PCT"] = g["DELIVERY_PCT"].ffill().fillna(0.0 if pd.isna(med_deliv) else med_deliv)
        deliv_ma = g["DELIVERY_PCT"].rolling(20).mean()
        g["DELIV_SPIKE"] = np.where(deliv_ma > 0, g["DELIVERY_PCT"] / (deliv_ma + 1e-9), 1.0)
    else:
        g["DELIV_SPIKE"] = 1.0

    g["IS_UNUSUAL"] = (g["VOL_SPIKE"] >= 2.0) | (g["ABS_RETURN"] >= 0.03)

    future_2pct = pd.concat(
        [(g["CLOSE"].shift(-i) / g["CLOSE"].shift(-(i - 1)) - 1.0).abs() >= 0.02 for i in range(1, 6)],
        axis=1,
    )
    g["TARGET_SWING_5D"] = future_2pct.any(axis=1).astype(int)
    g["VALID_SWING_TARGET"] = g["CLOSE"].shift(-5).notna()

    g["TARGET_NEXT_UP"] = (g["CLOSE"].shift(-1) > g["CLOSE"]).astype(int)
    g["VALID_NEXT_TARGET"] = g["CLOSE"].shift(-1).notna()

    return g


def prepare_training_dataset(dataset_dir: str = "dataset", out_path: str = "data/processed/master_features.csv") -> pd.DataFrame:
    raw = load_all_datasets(dataset_dir)
    frames = [build_features_for_stock(grp) for _, grp in raw.groupby("SYMBOL", sort=False)]
    full_df = pd.concat(frames, ignore_index=True)

    clean_df = full_df.dropna(subset=["SMA_50", "MOMENTUM_14", "SWING_SIZE_20D"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    clean_df.to_csv(out_path, index=False)
    return clean_df


if __name__ == "__main__":
    df = prepare_training_dataset()
    print(f"Prepared {len(df)} rows across {df['SYMBOL'].nunique()} stocks.")