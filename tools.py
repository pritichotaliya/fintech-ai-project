import numpy as np
import pandas as pd


_COLUMN_ALIASES = {
    "SYMBOL": "symbol",
    "SERIES": "series",
    "DATE": "date",
    "TIMESTAMP": "date",
    "PREV. CLOSE": "prev_close",
    "PREVIOUS CLOSE": "prev_close",
    "PREV CLOSE": "prev_close",
    "PREV_CLOSE": "prev_close",
    "OPEN PRICE": "open",
    "OPEN": "open",
    "HIGH PRICE": "high",
    "HIGH": "high",
    "LOW PRICE": "low",
    "LOW": "low",
    "LAST PRICE": "ltp",
    "LTP": "ltp",
    "CLOSE PRICE": "close",
    "CLOSE": "close",
    "TOTAL TRADED QUANTITY": "volume",
    "TOTTRDQTY": "volume",
    "VOLUME": "volume",
    "DELIVERY QTY": "delivery_qty",
    "DELIV. QTY": "delivery_qty",
    "DELIVERABLE QTY": "delivery_qty",
    "DELIVERY %": "delivery_pct",
    "DELIV. %": "delivery_pct",
    "% DLY QT TO TRADED QTY": "delivery_pct",
    "DELIVERY_PCT": "delivery_pct",
}


def _to_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan, "NAN": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_nse(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize an uploaded NSE Security-wise CSV/Excel DataFrame."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded file is empty.")

    df = raw_df.copy()
    df.columns = [
        " ".join(str(col).replace("\n", " ").split()).upper()
        for col in df.columns
    ]

    mapped = {}
    for col in df.columns:
        if col in _COLUMN_ALIASES:
            target = _COLUMN_ALIASES[col]
        elif "DATE" in col and "date" not in mapped.values():
            target = "date"
        else:
            continue
        if target not in mapped.values():
            mapped[col] = target

    df = df.rename(columns=mapped)

    if "date" not in df.columns:
        raise ValueError(f"Missing Date column. Found: {list(raw_df.columns)}")
    if "close" not in df.columns and "ltp" not in df.columns:
        raise ValueError(f"Missing Close Price column. Found: {list(raw_df.columns)}")

    if "series" in df.columns:
        df["series"] = df["series"].astype(str).str.strip().str.upper()
        df = df[df["series"] == "EQ"].copy()
        if df.empty:
            return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])

    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    for col in ("open", "high", "low", "prev_close", "ltp", "close", "volume", "delivery_pct"):
        if col in df.columns:
            df[col] = _to_numeric(df[col])

    if "close" not in df.columns:
        df["close"] = df["ltp"]
    else:
        if "ltp" in df.columns:
            df["close"] = df["close"].fillna(df["ltp"])

    df = df.dropna(subset=["close"]).copy()

    for col in ("open", "high", "low"):
        if col not in df.columns:
            df[col] = df["close"]
        else:
            df[col] = df[col].fillna(df["close"])

    if "volume" not in df.columns:
        df["volume"] = 0.0
    else:
        df["volume"] = df["volume"].fillna(0.0)

    if "symbol" not in df.columns:
        df["symbol"] = "STOCK"
    else:
        df["symbol"] = df["symbol"].astype(str).str.strip().str.upper().replace({"": "STOCK", "NAN": "STOCK"})

    df = (
        df.sort_values(["symbol", "date"])
        .drop_duplicates(subset=["symbol", "date"], keep="last")
        .reset_index(drop=True)
    )
    return df
