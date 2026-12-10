import numpy as np
import pandas as pd


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values("date").reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"])
    return d


def period_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute returns across standard lookback windows."""
    d = _prep(df)
    if len(d) < 2:
        return pd.DataFrame(columns=["Period", "Return %"])

    end_date = d["date"].iloc[-1]
    end_close = float(d["close"].iloc[-1])

    windows = [
        ("1 week", pd.DateOffset(weeks=1)),
        ("1 month", pd.DateOffset(months=1)),
        ("3 months", pd.DateOffset(months=3)),
        ("6 months", pd.DateOffset(months=6)),
        ("1 year", pd.DateOffset(years=1)),
    ]

    rows = []
    min_date = d["date"].iloc[0]
    for label, offset in windows:
        target_dt = end_date - offset
        if target_dt < min_date - pd.Timedelta(days=5):
            continue
        prior = d[d["date"] <= target_dt]
        base_row = prior.iloc[-1] if not prior.empty else d.iloc[0]
        base_close = float(base_row["close"])
        if base_close > 0:
            rows.append({"Period": label, "Return %": (end_close / base_close - 1.0) * 100.0})

    first_close = float(d["close"].iloc[0])
    if first_close > 0:
        rows.append({"Period": "Full file", "Return %": (end_close / first_close - 1.0) * 100.0})

    return pd.DataFrame(rows)


def drawdown_series(df: pd.DataFrame) -> pd.Series:
    """Return percentage decline from the running highest close."""
    d = _prep(df)
    closes = d["close"].astype(float)
    dd = ((closes / closes.cummax()) - 1.0) * 100.0
    return pd.Series(dd.values, index=d["date"], name="Decline (%)")


def risk_stats(df: pd.DataFrame) -> dict:
    """Compute core volatility, drawdown, VaR, and extreme-day metrics."""
    d = _prep(df)
    closes = d["close"].astype(float)
    daily_ret = closes.pct_change().dropna()

    last_close = float(closes.iloc[-1])
    high_val = float(d["high"].max()) if "high" in d.columns else float(closes.max())
    low_val = float(d["low"].min()) if "low" in d.columns else float(closes.min())

    if daily_ret.empty:
        return {
            "close": last_close,
            "ann_vol": 0.0,
            "avg_move": 0.0,
            "max_dd": 0.0,
            "cur_dd": 0.0,
            "var95": 0.0,
            "ret_per_risk": 0.0,
            "win_rate": 0.0,
            "best_day": 0.0,
            "best_date": "-",
            "worst_day": 0.0,
            "worst_date": "-",
            "high_1y": high_val,
            "low_1y": low_val,
        }

    ann_vol = float(daily_ret.std() * np.sqrt(250) * 100.0)
    avg_move = float(daily_ret.abs().mean() * 100.0)

    dd = ((closes / closes.cummax()) - 1.0) * 100.0
    max_dd = float(dd.min())
    cur_dd = float(((last_close / closes.max()) - 1.0) * 100.0)
    var95 = float(np.percentile(daily_ret * 100.0, 5))

    days_span = max((d["date"].iloc[-1] - d["date"].iloc[0]).days, 1)
    total_ret = (last_close / float(closes.iloc[0])) - 1.0
    ann_ret_pct = float(((1.0 + total_ret) ** (365.0 / days_span) - 1.0) * 100.0)
    ret_per_risk = (ann_ret_pct / ann_vol) if ann_vol > 1e-6 else 0.0

    win_rate = float((daily_ret > 0).mean() * 100.0)

    best_idx = daily_ret.idxmax()
    worst_idx = daily_ret.idxmin()

    return {
        "close": last_close,
        "ann_vol": ann_vol,
        "avg_move": avg_move,
        "max_dd": max_dd,
        "cur_dd": cur_dd,
        "var95": var95,
        "ret_per_risk": ret_per_risk,
        "win_rate": win_rate,
        "best_day": float(daily_ret.loc[best_idx] * 100.0),
        "best_date": d.loc[best_idx, "date"].strftime("%d-%b-%Y"),
        "worst_day": float(daily_ret.loc[worst_idx] * 100.0),
        "worst_date": d.loc[worst_idx, "date"].strftime("%d-%b-%Y"),
        "high_1y": high_val,
        "low_1y": low_val,
    }


def trend_view(df: pd.DataFrame) -> dict:
    """Determine trend state and 20-day support/resistance levels."""
    d = _prep(df)
    closes = d["close"].astype(float)
    last_close = float(closes.iloc[-1])

    sma20 = float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else float(closes.mean())
    sma50 = float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else float(closes.mean())

    if last_close > sma50 and sma20 > sma50:
        trend = "Uptrend"
    elif last_close < sma50 and sma20 < sma50:
        trend = "Downtrend"
    else:
        trend = "Sideways"

    recent = d.tail(20)
    support = float(recent["low"].min()) if "low" in recent.columns else float(recent["close"].min())
    resistance = float(recent["high"].max()) if "high" in recent.columns else float(recent["close"].max())

    delta = closes.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi14 = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0

    return {
        "trend": trend,
        "sma20": sma20,
        "sma50": sma50,
        "support": support,
        "resistance": resistance,
        "rsi14": rsi14,
    }


def risk_score(rs: dict) -> tuple[int, str]:
    """Compute the 0-100 risk score and Low/Medium/High label."""
    score = int(round(
        40.0 * min(abs(rs["ann_vol"]) / 60.0, 1.0)
        + 30.0 * min(abs(rs["max_dd"]) / 40.0, 1.0)
        + 30.0 * min(abs(rs["var95"]) / 4.0, 1.0)
    ))
    score = max(0, min(100, score))

    if score < 35:
        label = "Low"
    elif score <= 60:
        label = "Medium"
    else:
        label = "High"
    return score, label
