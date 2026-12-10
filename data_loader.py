import glob
import os
import pandas as pd
import numpy as np


def _find_date_column(columns: list[str]) -> str | None:
    if "DATE" in columns:
        return "DATE"
    for col in columns:
        if "DATE" in col:
            return col
    return None


def load_single_nse_excel(file_path: str, symbol_override: str | None = None) -> pd.DataFrame:
    """Parse an NSE eq_security Excel export into a clean chronological DataFrame."""
    df = pd.read_excel(file_path, engine="openpyxl")

    # Normalize headers to uppercase without extra whitespace
    df.columns = [str(col).strip().upper().replace("\n", " ") for col in df.columns]

    rename_map = {
        "PREV. CLOSE": "PREV_CLOSE",
        "PREVIOUS CLOSE": "PREV_CLOSE",
        "PREV CLOSE": "PREV_CLOSE",
        "NO OF TRADES": "NO_OF_TRADES",
        "NO. OF TRADES": "NO_OF_TRADES",
        "DELIVERY QTY": "DELIVERY_QTY",
        "DELIV. QTY": "DELIVERY_QTY",
        "DELIVERY %": "DELIVERY_PCT",
        "DELIV. %": "DELIVERY_PCT",
        "% DLY QT TO TRADED QTY": "DELIVERY_PCT",
        "TOTAL TRADED QUANTITY": "VOLUME",
        "TOTTRDQTY": "VOLUME",
    }
    df = df.rename(columns=rename_map)

    date_col = _find_date_column(list(df.columns))
    if date_col is None:
        raise KeyError(f"No DATE column found in {file_path}. Columns: {list(df.columns)}")
    if date_col != "DATE":
        df = df.rename(columns={date_col: "DATE"})

    if "SERIES" in df.columns:
        df["SERIES"] = df["SERIES"].astype(str).str.strip().str.upper()
        eq_df = df[df["SERIES"] == "EQ"].copy()
        if not eq_df.empty:
            df = eq_df

    df["DATE"] = pd.to_datetime(df["DATE"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["DATE"]).sort_values("DATE").drop_duplicates(subset=["DATE"]).reset_index(drop=True)

    numeric_cols = [
        "OPEN", "HIGH", "LOW", "PREV_CLOSE", "LTP", "CLOSE",
        "VWAP", "VOLUME", "VALUE", "NO_OF_TRADES", "DELIVERY_QTY", "DELIVERY_PCT"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace({"-": np.nan, "nan": np.nan, "NAN": np.nan, "": np.nan})
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "CLOSE" not in df.columns and "LTP" in df.columns:
        df["CLOSE"] = df["LTP"]

    if symbol_override:
        symbol = symbol_override.upper()
    else:
        base = os.path.basename(file_path)
        parts = base.replace("Data for ", "").split(" - ")
        symbol = parts[0].strip().upper() if parts else "UNKNOWN"

    df["SYMBOL"] = symbol
    return df


def load_all_datasets(dataset_dir: str = "dataset") -> pd.DataFrame:
    """Load and concatenate all NSE Excel files in the dataset folder."""
    files = sorted(glob.glob(os.path.join(dataset_dir, "*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in '{dataset_dir}'")

    frames = [load_single_nse_excel(f) for f in files]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    raw_df = load_all_datasets("dataset")
    print(f"Loaded {raw_df['SYMBOL'].nunique()} stocks | Total rows: {len(raw_df)}")
    print("Date range:", raw_df["DATE"].min().date(), "to", raw_df["DATE"].max().date())