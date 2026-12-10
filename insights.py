import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.train_ml import FEATURE_COLS, FEATURE_LABELS, PCT_SCALE_COLS


def _extract_tree_estimators(model) -> list:
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        estimators = []
        for cc in model.calibrated_classifiers_:
            est = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
            if est is not None:
                estimators.append(est)
        if estimators:
            return estimators
    return [model]


def _extract_class1_shap(shap_vals) -> np.ndarray:
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])[0]
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr[0]


def explain(model, last: pd.DataFrame, feats: pd.DataFrame) -> list[dict]:
    """Compute top-3 SHAP feature explanations for the latest observation."""
    cols = list(last.columns) if len(last.columns) else FEATURE_COLS
    estimators = _extract_tree_estimators(model)

    shap_vectors = []
    for est in estimators:
        explainer = shap.TreeExplainer(est)
        sv = _extract_class1_shap(explainer.shap_values(last))
        shap_vectors.append(sv)

    sv_mean = np.mean(shap_vectors, axis=0)
    medians = feats[cols].median()
    ranked_idx = np.argsort(np.abs(sv_mean))[::-1][:3]

    reasons = []
    for idx in ranked_idx:
        col = cols[idx]
        val = float(last[col].iloc[0])
        med = float(medians[col]) if pd.notna(medians[col]) else val
        impact = float(sv_mean[idx])

        if col in PCT_SCALE_COLS:
            val_disp = val * 100.0
            med_disp = med * 100.0
        else:
            val_disp = val
            med_disp = med

        label, typ_tpl, val_tpl = FEATURE_LABELS.get(col, (col, "typical: {med:.2f}", "{val:.2f}"))
        now_str = val_tpl.format(val=val_disp)
        typ_raw = typ_tpl.format(med=med_disp)
        typ_str = typ_raw.replace("typical: ", "")

        reasons.append({
            "factor": label,
            "now": now_str,
            "typical": typ_str,
            "effect": "raises" if impact >= 0 else "lowers",
        })
    return reasons


def big_move_base_rate(df: pd.DataFrame) -> float:
    """Historical percentage of days followed by a >= 2% move within 5 trading days."""
    d = df.sort_values("date").reset_index(drop=True)
    closes = d["close"].astype(float).values
    if len(closes) < 7:
        return 0.0

    hits = []
    for i in range(len(closes) - 5):
        c0 = closes[i]
        if c0 <= 0:
            continue
        max_move = np.max(np.abs(closes[i + 1: i + 6] / c0 - 1.0))
        hits.append(max_move >= 0.02)

    return float(np.mean(hits) * 100.0) if hits else 0.0


def returns_by_freq(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Compute Daily, Weekly, or Monthly percentage returns indexed by real trading date."""
    d = df.sort_values("date").copy()
    d["date"] = pd.to_datetime(d["date"])

    if freq == "Daily":
        out = pd.DataFrame({
            "date": d["date"],
            "ret": d["close"].pct_change() * 100.0,
        }).dropna()
        return out.reset_index(drop=True)

    rule = "W-FRI" if freq == "Weekly" else "ME"
    grouped = (
        d.groupby(pd.Grouper(key="date", freq=rule))
        .agg(date=("date", "last"), close=("close", "last"))
        .dropna()
        .reset_index(drop=True)
    )
    grouped["ret"] = grouped["close"].pct_change() * 100.0
    return grouped[["date", "ret"]].dropna().reset_index(drop=True)


def flag_unusual(df: pd.DataFrame) -> pd.DataFrame:
    """Flag days with volume >= 2x 20-day avg or |daily return| >= 3%."""
    d = df.sort_values("date").reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"])
    d["daily_ret"] = d["close"].astype(float).pct_change()
    d["ret_pct"] = d["daily_ret"] * 100.0
    d["vol_20"] = d["daily_ret"].rolling(20).std()

    vol_ma = d["volume"].astype(float).rolling(20).mean()
    d["vol_ratio"] = np.where(vol_ma > 0, d["volume"].astype(float) / vol_ma, 0.0)

    reasons = []
    unusual_flags = []
    for _, row in d.iterrows():
        parts = []
        vr = row["vol_ratio"]
        rp = row["ret_pct"]
        if pd.notna(vr) and vr >= 2.0:
            parts.append(f"Volume {vr:.1f}x normal")
        if pd.notna(rp) and abs(rp) >= 3.0:
            parts.append(f"Price moved {rp:+.1f}%")
        is_u = len(parts) > 0
        unusual_flags.append(is_u)
        reasons.append(" and ".join(parts) if is_u else "")

    d["unusual"] = unusual_flags
    d["flag"] = np.where(d["unusual"], 1, 0)
    d["reason"] = reasons
    return d


def extra_stats(view: pd.DataFrame) -> dict:
    """Compute winning/losing day averages, longest losing streak, and days since high."""
    d = view.sort_values("date").reset_index(drop=True)
    rets = d["close"].astype(float).pct_change().dropna() * 100.0

    up = rets[rets > 0]
    down = rets[rets < 0]
    avg_up = float(up.mean()) if not up.empty else 0.0
    avg_down = float(down.mean()) if not down.empty else 0.0

    longest = 0
    current = 0
    for r in rets:
        if r < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    high_pos = int(np.argmax(d["close"].astype(float).values))
    days_since_high = max(0, len(d) - 1 - high_pos)

    return {
        "avg_up": avg_up,
        "avg_down": avg_down,
        "losing_streak": int(longest),
        "days_since_high": int(days_since_high),
    }


def executive_summary(
    symbol: str,
    last_d: str,
    first_d: str,
    n_days: int,
    rets: pd.DataFrame,
    rs_full: dict,
    tv: dict,
    score_full: int,
    label_full: str,
    p_big: float | None,
    base: float,
    reasons_big: list[dict],
) -> str:
    """Build a concise plain-English executive summary in Markdown."""
    r_map = rets.set_index("Period")["Return %"] if not rets.empty else pd.Series(dtype=float)

    perf_bits = []
    for p_name in ("1 week", "1 month", "3 months", "1 year", "Full file"):
        if p_name in r_map:
            perf_bits.append(f"{p_name}: **{r_map[p_name]:+.2f}%**")
    perf_str = ", ".join(perf_bits) if perf_bits else "not enough data"

    lines = [
        f"- **Price & recent performance:** **{symbol}** closed at **₹{rs_full['close']:,.2f}** on **{last_d}** "
        f"(covering {first_d} to {last_d}, {n_days} trading days). Period returns: {perf_str}.",
        f"- **Trend & key levels:** Price is currently in a **{tv['trend']}** with a 14-day momentum reading of "
        f"**{tv['rsi14']:.0f}/100**. Recent 20-day support is around **₹{tv['support']:,.2f}** and resistance is "
        f"near **₹{tv['resistance']:,.2f}**.",
        f"- **Risk profile:** Overall risk is **{label_full} ({score_full}/100)**, with annualised price swings of "
        f"**{rs_full['ann_vol']:.1f}%**, largest peak-to-trough decline of **{rs_full['max_dd']:.1f}%**, "
        f"and a 1-in-20 bad-day loss of **{rs_full['var95']:.2f}%**.",
    ]

    if p_big is not None:
        driver_txt = ""
        if reasons_big:
            top = reasons_big[0]
            driver_txt = f" Top driver: {top['factor']} is {top['now']} (typical: {top['typical']})."
        lines.append(
            f"- **5-day swing outlook:** The model estimates a **{p_big:.0f}%** chance of a **2%+ move** in the next "
            f"5 trading days (historical base rate in this file: **{base:.0f}%**).{driver_txt}"
        )

    return "\n".join(lines)


def price_chart(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> alt.Chart:
    d = df.sort_values("date").copy()
    d["date"] = pd.to_datetime(d["date"])
    d["Close"] = d["close"].astype(float)
    d["20-day avg"] = d["Close"].rolling(20).mean()
    d["50-day avg"] = d["Close"].rolling(50).mean()

    w = d[(d["date"] >= start) & (d["date"] <= end)]
    melted = w.melt(
        id_vars=["date"],
        value_vars=["Close", "20-day avg", "50-day avg"],
        var_name="Series",
        value_name="Price",
    ).dropna()

    return (
        alt.Chart(melted)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("Price:Q", title="Price (₹)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Close", "20-day avg", "50-day avg"],
                    range=["#2563eb", "#f59e0b", "#10b981"],
                ),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%d-%b-%Y"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("Price:Q", title="Price (₹)", format=",.2f"),
            ],
        )
        .properties(height=360)
        .interactive()
    )


def returns_chart(rf: pd.DataFrame, freq: str) -> alt.Chart:
    data = rf.copy()
    data["Direction"] = np.where(data["ret"] >= 0, "Gain", "Loss")
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("date:T", title="Period ending"),
            y=alt.Y("ret:Q", title=f"{freq} return (%)"),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=["Gain", "Loss"], range=["#16a34a", "#dc2626"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Period ending", format="%d-%b-%Y"),
                alt.Tooltip("ret:Q", title="Return (%)", format="+.2f"),
            ],
        )
        .properties(height=320)
        .interactive()
    )


def unusual_chart(fxw: pd.DataFrame) -> alt.Chart:
    base = alt.Chart(fxw).encode(x=alt.X("date:T", title="Date"))
    line = base.mark_line(color="#2563eb", strokeWidth=2).encode(
        y=alt.Y("close:Q", title="Close (₹)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("date:T", title="Date", format="%d-%b-%Y"),
            alt.Tooltip("close:Q", title="Close (₹)", format=",.2f"),
        ],
    )
    pts = (
        base.transform_filter(alt.datum.unusual == True)
        .mark_circle(color="#dc2626", size=75)
        .encode(
            y=alt.Y("close:Q"),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%d-%b-%Y"),
                alt.Tooltip("close:Q", title="Close (₹)", format=",.2f"),
                alt.Tooltip("reason:N", title="Why unusual"),
            ],
        )
    )
    return (line + pts).properties(height=340).interactive()


def volume_chart(fxw: pd.DataFrame) -> alt.Chart:
    data = fxw.copy()
    data["Kind"] = np.where(data["unusual"], "Unusual day", "Normal day")
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("volume:Q", title="Shares traded"),
            color=alt.Color(
                "Kind:N",
                scale=alt.Scale(domain=["Normal day", "Unusual day"], range=["#94a3b8", "#dc2626"]),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%d-%b-%Y"),
                alt.Tooltip("volume:Q", title="Shares traded", format=",.0f"),
                alt.Tooltip("vol_ratio:Q", title="Volume vs 20d avg", format=".1f"),
                alt.Tooltip("reason:N", title="Why unusual"),
            ],
        )
        .properties(height=220)
        .interactive()
    )
