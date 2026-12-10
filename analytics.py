import numpy as np
import pandas as pd


def filter_by_window(df: pd.DataFrame, window_mode: str, custom_start=None, custom_end=None) -> pd.DataFrame:
    """Filter chronological stock DataFrame to the chosen window without mutating the full DataFrame."""
    d = df.sort_values("DATE").copy()
    if d.empty:
        return d

    max_dt = d["DATE"].max()
    if window_mode == "Last 6 months":
        start_dt = max_dt - pd.DateOffset(months=6)
    elif window_mode == "Last 3 months":
        start_dt = max_dt - pd.DateOffset(months=3)
    elif window_mode == "Last 1 month":
        start_dt = max_dt - pd.DateOffset(months=1)
    elif window_mode == "Custom" and custom_start is not None and custom_end is not None:
        start_dt = pd.to_datetime(custom_start)
        end_dt = pd.to_datetime(custom_end)
        return d[(d["DATE"] >= start_dt) & (d["DATE"] <= end_dt)].copy()
    else:
        return d

    return d[d["DATE"] >= start_dt].copy()


def compute_risk_profile(df: pd.DataFrame) -> dict:
    """Compute exact Risk Score, Risk Level, Trend, and all 10 Risk Profile rows."""
    d = df.sort_values("DATE").copy()
    rets = d["DAILY_RETURN"].dropna()
    closes = d["CLOSE"].dropna()

    if len(closes) < 2 or len(rets) < 2:
        return {
            "risk_score": 0,
            "risk_level": "Low",
            "trend": "Sideways",
            "table": [],
            "drawdown_series": pd.Series(dtype=float),
            "rolling_swing_series": pd.Series(dtype=float),
        }

    # Annualised price swings (volatility) & return
    ann_swing_pct = float(rets.std() * np.sqrt(250) * 100.0)
    avg_daily_move_pct = float(rets.abs().mean() * 100.0)

    # Peak-to-trough decline across the period
    cum_max = closes.cummax()
    dd_pct = ((closes / cum_max) - 1.0) * 100.0
    max_decline_pct = float(abs(dd_pct.min()))
    below_high_pct = float(((closes.iloc[-1] / closes.max()) - 1.0) * 100.0)

    # Bad day (1 in 20 -> 5th percentile of daily returns)
    bad_day_pct = float(abs(np.percentile(rets, 5)) * 100.0)

    # Annualised return & return per unit of risk
    total_days = max((d["DATE"].iloc[-1] - d["DATE"].iloc[0]).days, 1)
    total_ret = (closes.iloc[-1] / closes.iloc[0]) - 1.0
    ann_ret_pct = float(((1.0 + total_ret) ** (365.0 / total_days) - 1.0) * 100.0)
    ret_per_risk = (ann_ret_pct / ann_swing_pct) if ann_swing_pct > 1e-6 else 0.0

    # Win/loss day stats
    gain_days = rets[rets > 0]
    loss_days = rets[rets < 0]
    days_gain_pct = float((len(gain_days) / len(rets)) * 100.0)
    avg_gain_pct = float(gain_days.mean() * 100.0) if len(gain_days) > 0 else 0.0
    avg_loss_pct = float(loss_days.mean() * 100.0) if len(loss_days) > 0 else 0.0

    # Exact Risk Score formula from spec:
    # 40 * min(swings/60%, 1) + 30 * min(largest_decline/40%, 1) + 30 * min(bad_day_loss/4%, 1)
    risk_score = int(round(
        40.0 * min(ann_swing_pct / 60.0, 1.0)
        + 30.0 * min(max_decline_pct / 40.0, 1.0)
        + 30.0 * min(bad_day_pct / 4.0, 1.0)
    ))
    risk_score = max(0, min(100, risk_score))

    if risk_score < 35:
        risk_level = "Low"
    elif risk_score <= 60:
        risk_level = "Medium"
    else:
        risk_level = "High"

    # Trend rule from spec:
    # Uptrend if price > 50-day avg and 20-day avg > 50-day avg; Downtrend if both < 50-day avg
    last_close = float(closes.iloc[-1])
    sma20 = float(d["SMA_20"].iloc[-1]) if pd.notna(d["SMA_20"].iloc[-1]) else last_close
    sma50 = float(d["SMA_50"].iloc[-1]) if pd.notna(d["SMA_50"].iloc[-1]) else last_close

    if last_close > sma50 and sma20 > sma50:
        trend = "Uptrend"
    elif last_close < sma50 and sma20 < sma50:
        trend = "Downtrend"
    else:
        trend = "Sideways"

    table_rows = [
        {"Measure": "Risk score", "Value": f"{risk_score}/100 ({risk_level})", "What it means": "Combines price swings, biggest decline and bad-day loss."},
        {"Measure": "Price swings (annualised)", "Value": f"{ann_swing_pct:.1f}%", "What it means": "How much the price moves over a year. Higher means more unstable."},
        {"Measure": "Average daily move", "Value": f"{avg_daily_move_pct:.2f}%", "What it means": "Typical size of a one-day move, up or down."},
        {"Measure": "Largest peak-to-trough decline", "Value": f"-{max_decline_pct:.1f}%", "What it means": "Biggest fall from a high point to a later low point."},
        {"Measure": "Below the period's highest close", "Value": f"{below_high_pct:.1f}%", "What it means": "How far the latest price is from the best level in this period."},
        {"Measure": "Loss on a bad day (1 in 20)", "Value": f"-{bad_day_pct:.2f}%", "What it means": "On 19 days out of 20 the loss was smaller than this."},
        {"Measure": "Return earned per unit of risk", "Value": f"{ret_per_risk:.2f}", "What it means": "Yearly return divided by yearly price swings. Higher is better."},
        {"Measure": "Days with a gain", "Value": f"{days_gain_pct:.0f}%", "What it means": "Share of days the price closed higher than the day before."},
        {"Measure": "Average gain on a rising day", "Value": f"+{avg_gain_pct:.2f}%", "What it means": "Typical size of a winning day."},
        {"Measure": "Average loss on a falling day", "Value": f"{avg_loss_pct:.2f}%", "What it means": "Typical size of a losing day."},
    ]

    rolling_swing = (d["DAILY_RETURN"].rolling(20).std() * np.sqrt(250) * 100.0)

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "trend": trend,
        "table": table_rows,
        "drawdown_series": pd.Series(dd_pct.values, index=d["DATE"]),
        "rolling_swing_series": pd.Series(rolling_swing.values, index=d["DATE"]),
        "ann_swing_pct": ann_swing_pct,
        "avg_daily_move_pct": avg_daily_move_pct,
        "max_decline_pct": max_decline_pct,
        "below_high_pct": below_high_pct,
        "bad_day_pct": bad_day_pct,
        "momentum": float(d["MOMENTUM_14"].iloc[-1]) if pd.notna(d["MOMENTUM_14"].iloc[-1]) else 50.0,
    }


def compute_period_returns(df: pd.DataFrame, freq: str = "Monthly") -> dict:
    """Compute Daily, Weekly, or Monthly period returns, summary cards, and table."""
    d = df.sort_values("DATE").set_index("DATE")
    if freq == "Daily":
        series = d["CLOSE"].pct_change().dropna() * 100.0
        labels = series.index.strftime("%d-%b-%Y")
    elif freq == "Weekly":
        wk_close = d["CLOSE"].resample("W-FRI").last().dropna()
        series = wk_close.pct_change().dropna() * 100.0
        labels = series.index.strftime("%d-%b-%Y")
    else:
        mo_close = d["CLOSE"].resample("ME").last().dropna()
        series = mo_close.pct_change().dropna() * 100.0
        labels = series.index.strftime("%b %Y")

    if series.empty:
        return {
            "count": 0,
            "gain_pct": 0.0,
            "best_val": "0.00%",
            "best_label": "-",
            "worst_val": "0.00%",
            "worst_label": "-",
            "chart_df": pd.DataFrame(columns=["Period", "Return (%)"]),
            "table_df": pd.DataFrame(columns=["Period", "Return (%)"]),
        }

    best_idx = int(np.argmax(series.values))
    worst_idx = int(np.argmin(series.values))
    gain_share = float((series.values > 0).mean() * 100.0)

    chart_df = pd.DataFrame({
        "Period": list(labels),
        "Return (%)": np.round(series.values, 2),
    })

    return {
        "count": len(series),
        "gain_pct": gain_share,
        "best_val": f"{series.values[best_idx]:+.2f}%",
        "best_label": list(labels)[best_idx],
        "worst_val": f"{series.values[worst_idx]:+.2f}%",
        "worst_label": list(labels)[worst_idx],
        "chart_df": chart_df,
        "table_df": chart_df.iloc[::-1].reset_index(drop=True),
    }


def get_unusual_days(df: pd.DataFrame) -> dict:
    """Identify days where volume >= 2x 20-day avg OR |daily return| >= 3%."""
    d = df.sort_values("DATE").copy()
    d["RET_PCT"] = d["DAILY_RETURN"] * 100.0
    reasons = []
    mask = []

    for _, row in d.iterrows():
        vol_spike = row.get("VOL_SPIKE", np.nan)
        ret_pct = row.get("RET_PCT", np.nan)
        reasons_row = []

        if pd.notna(vol_spike) and vol_spike >= 2.0:
            reasons_row.append(f"Trading volume {vol_spike:.1f}x normal")
        if pd.notna(ret_pct) and abs(ret_pct) >= 3.0:
            reasons_row.append(f"Price moved {ret_pct:+.1f}%")

        is_unusual = len(reasons_row) > 0
        mask.append(is_unusual)
        reasons.append(" and ".join(reasons_row) if is_unusual else "")

    d["IS_UNUSUAL"] = mask
    d["REASON"] = reasons

    unusual_df = d[d["IS_UNUSUAL"]].copy()
    max_spike = float(d["VOL_SPIKE"].max()) if d["VOL_SPIKE"].notna().any() else 0.0
    max_spike_date = (
        d.loc[d["VOL_SPIKE"].idxmax(), "DATE"].strftime("%d-%b-%Y")
        if d["VOL_SPIKE"].notna().any()
        else "-"
    )

    display_table = pd.DataFrame({
        "Date": unusual_df["DATE"].dt.strftime("%d-%b-%Y"),
        "Close (₹)": unusual_df["CLOSE"].round(2),
        "Why it is unusual": unusual_df["REASON"],
    }).iloc[::-1].reset_index(drop=True)

    return {
        "count": len(unusual_df),
        "max_spike": max_spike,
        "max_spike_date": max_spike_date,
        "full_df": d,
        "table_df": display_table,
    }