import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURE_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "sma_20_ratio",
    "sma_50_ratio",
    "vol_20d",
    "vol_spike_20d",
    "intraday_range",
]


def clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan}),
        errors="coerce",
    )


def find_csv_files(project_root: str) -> list[str]:
    candidate_dirs = [
        os.path.join(project_root, "dataset"),
        project_root,
        os.path.join(project_root, "data"),
    ]
    exclude_dirs = {
        os.path.normpath(os.path.join(project_root, "models")),
        os.path.normpath(os.path.join(project_root, ".venv")),
        os.path.normpath(os.path.join(project_root, "venv")),
        os.path.normpath(os.path.join(project_root, "app")),
        os.path.normpath(os.path.join(project_root, "src")),
    }

    found: list[str] = []
    seen: set[str] = set()

    for root in candidate_dirs:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            norm_dir = os.path.normpath(dirpath)
            if any(
                norm_dir == ex or norm_dir.startswith(ex + os.sep)
                for ex in exclude_dirs
            ):
                dirnames[:] = []
                continue

            for fname in sorted(filenames):
                if not fname.lower().endswith(".csv"):
                    continue
                if fname.lower() == "master_features.csv":
                    continue
                if fname.lower().startswith("data for ") or " - all from " in fname.lower():
                    full_path = os.path.normpath(os.path.join(dirpath, fname))
                    if full_path not in seen:
                        seen.add(full_path)
                        found.append(full_path)

    if found:
        return found

    # Fallback: any CSV under dataset/ or project_root (excluding master_features.csv)
    for pat in [
        os.path.join(project_root, "dataset", "**", "*.csv"),
        os.path.join(project_root, "*.csv"),
    ]:
        for p in sorted(glob.glob(pat, recursive=True)):
            norm_p = os.path.normpath(p)
            if os.path.basename(norm_p).lower() != "master_features.csv" and norm_p not in seen:
                seen.add(norm_p)
                found.append(norm_p)

    if found:
        return found

    raise FileNotFoundError(
        f"No NSE CSV files found under '{os.path.join(project_root, 'dataset')}' or '{project_root}'."
    )


def build_phase1_stock_df(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    if "Series" in df.columns:
        eq = df[df["Series"].astype(str).str.strip() == "EQ"]
        if not eq.empty:
            df = eq.copy()

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = (
        df.dropna(subset=["Date"])
        .sort_values("Date")
        .drop_duplicates(subset=["Date"])
        .reset_index(drop=True)
    )

    for col in ["Open Price", "High Price", "Low Price", "Close Price", "Total Traded Quantity"]:
        if col in df.columns:
            df[col] = clean_numeric(df[col])

    close = df["Close Price"]
    volume = df["Total Traded Quantity"]
    ret_1d = close.pct_change(1)
    fwd_5d = close.shift(-5) / close - 1.0

    symbol = (
        str(df["Symbol"].iloc[0]).strip()
        if "Symbol" in df.columns and not df.empty
        else os.path.basename(csv_path)
    )

    return pd.DataFrame(
        {
            "Date": df["Date"],
            "Symbol": symbol,
            "ret_1d": ret_1d,
            "ret_5d": close.pct_change(5),
            "ret_20d": close.pct_change(20),
            "sma_20_ratio": close / close.rolling(20).mean() - 1.0,
            "sma_50_ratio": close / close.rolling(50).mean() - 1.0,
            "vol_20d": ret_1d.rolling(20).std(),
            "vol_spike_20d": volume / volume.rolling(20).mean(),
            "intraday_range": (df["High Price"] - df["Low Price"]) / close,
            "target_swing5": (fwd_5d.abs() >= 0.02).astype(float),
        }
    )


def main() -> None:
    project_root = os.path.abspath(os.path.dirname(__file__))
    csv_files = find_csv_files(project_root)
    print(f"Loaded {len(csv_files)} CSV files:")
    for path in csv_files:
        print(f"  - {path}")

    stock_frames = [build_phase1_stock_df(path) for path in csv_files]
    full_df = pd.concat(stock_frames, ignore_index=True)

    clean_df = (
        full_df.dropna(subset=FEATURE_COLS + ["target_swing5"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    split_idx = int(len(clean_df) * 0.8)
    train_df = clean_df.iloc[:split_idx]
    test_df = clean_df.iloc[split_idx:]

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["target_swing5"].astype(int)
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["target_swing5"].astype(int)

    baseline_acc = max(float(y_test.mean()), 1.0 - float(y_test.mean()))

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    print(f"Usable rows:     {len(clean_df)} (train={len(X_train)}, test={len(X_test)})")
    print(f"Training time:   {train_seconds:.3f}s")
    print(f"Train accuracy:  {train_acc:.1%}")
    print(f"Test accuracy:   {test_acc:.1%}")
    print(f"Baseline acc:    {baseline_acc:.1%}")


if __name__ == "__main__":
    main()