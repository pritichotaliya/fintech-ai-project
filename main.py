import io
import os
import sys
from functools import partial

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.analytics import (
    compute_period_returns,
    compute_risk_profile,
    filter_by_window,
    get_unusual_days,
)
from src.downloads import (
    download_button,
    fig_area,
    fig_hist,
    fig_line,
    fig_price,
    fig_returns,
    fig_table,
    fig_text,
    fig_unusual,
    price_frame,
    summary_lines,
    title_row,
)
from src.features import build_features_for_stock, prepare_training_dataset
from src.train_ml import predict_stock_outlooks, train_all_models

st.set_page_config(page_title="Stock Research Assistant", layout="wide")

if "zoom_level" not in st.session_state:
    st.session_state.zoom_level = 100

st.markdown(
    """
    <style>
    [data-testid="stAppDeployButton"], .stDeployButton, #MainMenu, footer {
        display: none !important;
    }
    [data-testid="stElementToolbar"] {
        display: none !important;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stSidebar"], [data-testid="stBottom"], .block-container {
        background-color: #f7f7f7 !important;
        color: #000000 !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp label, .stApp span, .stApp li, .stApp small {
        color: #000000 !important;
    }
    .block-container {
        padding-top: 2rem;
        max-width: 1400px;
    }
    [data-testid="stMetric"] {
        background-color: #f7f7f7 !important;
        border: 1px solid #d4d4d4 !important;
        border-radius: 12px;
        padding: 14px 18px;
    }
    [data-testid="stAlert"] {
        background-color: #f7f7f7 !important;
        border: 1px solid #d4d4d4 !important;
        color: #000000 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #f7f7f7 !important;
        border: 1px dashed #999999 !important;
        color: #000000 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #f7f7f7 !important;
        color: #000000 !important;
        border: 1px solid #888888 !important;
    }
    .dl-icon-btn > button {
        background-color: #f7f7f7 !important;
        border: 1px solid #888888 !important;
        min-width: 44px !important;
        width: 44px !important;
        height: 44px !important;
        padding: 0 !important;
        border-radius: 10px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    .zoom-ctrl-btn > button {
        background-color: #f7f7f7 !important;
        color: #000000 !important;
        border: 1px solid #888888 !important;
        min-width: 40px !important;
        width: 40px !important;
        height: 40px !important;
        padding: 0 !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
    }
    [data-testid="stButton"] {
        display: flex;
        justify-content: flex-end;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

components.html(
    f"""
    <script>
    (function() {{
        const doc = window.parent.document;
        const zoomVal = "{st.session_state.zoom_level}%";
        const targets = [
            "Price and returns",
            "Monthly returns",
            "Weekly returns",
            "Daily returns",
            "Unusual trading days in the selected period",
            "Outlook and reliability"
        ];
        const svgMarkup = `
            <svg viewBox="0 0 100 100" width="24" height="24" fill="none" stroke="#000000"
                 stroke-width="8.5" stroke-linecap="round" stroke-linejoin="round"
                 role="img" aria-label="Download icon">
              <path d="M 41 13.5 A 38 38 0 1 0 59 13.5" />
              <line x1="50" y1="10" x2="50" y2="71" />
              <polyline points="32.5,53.5 50,71 67.5,53.5" />
            </svg>
        `;

        function syncUI() {{
            const nodes = doc.querySelectorAll("h2, h3, [data-testid='stMarkdownContainer'] p");
            nodes.forEach((el) => {{
                const txt = (el.textContent || "").trim();
                if (targets.some((t) => txt === t || txt.startsWith(t))) {{
                    let cur = el.closest("[data-testid='stVerticalBlock']");
                    while (cur && cur.parentElement) {{
                        const parent = cur.parentElement;
                        if (parent.getAttribute("data-testid") === "stVerticalBlock") {{
                            cur.style.zoom = zoomVal;
                            break;
                        }}
                        cur = parent;
                    }}
                }}
            }});

            doc.querySelectorAll("button").forEach((btn) => {{
                const raw = (btn.textContent || "").trim();
                const titleAttr = btn.getAttribute("title") || "";
                if (raw === "+" || raw === "-") {{
                    const wrap = btn.closest("[data-testid='stButton']");
                    if (wrap) wrap.classList.add("zoom-ctrl-btn");
                    return;
                }}
                if (raw === "DL" || raw === "" || titleAttr.startsWith("Download ")) {{
                    const wrap = btn.closest("[data-testid='stButton']");
                    if (wrap) wrap.classList.add("dl-icon-btn");
                    if (!btn.querySelector("svg")) {{
                        btn.innerHTML = svgMarkup;
                    }}
                }}
            }});
        }}

        syncUI();
        const obs = new MutationObserver(syncUI);
        obs.observe(doc.body, {{ childList: true, subtree: true }});
    }})();
    </script>
    """,
    height=0,
)


@st.cache_resource
def load_artifacts():
    model_path = os.path.join(PROJECT_ROOT, "models", "stock_research_models.joblib")
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "master_features.csv")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    if not os.path.exists(data_path):
        prepare_training_dataset(
            dataset_dir=os.path.join(PROJECT_ROOT, "dataset"),
            out_path=data_path,
        )
    return train_all_models(
        data_path=data_path,
        models_dir=os.path.join(PROJECT_ROOT, "models"),
    )


def normalize_nse_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [str(c).strip().upper().replace("\n", " ") for c in df.columns]
    alias_map = {
        "PREV. CLOSE": "PREV_CLOSE",
        "PREVIOUS CLOSE": "PREV_CLOSE",
        "PREV CLOSE": "PREV_CLOSE",
        "CLOSE PRICE": "CLOSE",
        "OPEN PRICE": "OPEN",
        "HIGH PRICE": "HIGH",
        "LOW PRICE": "LOW",
        "TOTAL TRADED QUANTITY": "VOLUME",
        "TOTTRDQTY": "VOLUME",
        "% DLY QT TO TRADED QTY": "DELIVERY_PCT",
        "DELIVERY %": "DELIVERY_PCT",
    }
    df = df.rename(columns=alias_map)

    if "SERIES" in df.columns:
        eq = df[df["SERIES"].astype(str).str.strip() == "EQ"].copy()
        if not eq.empty:
            df = eq

    if "DATE" not in df.columns:
        raise ValueError("DATE column not found in uploaded file.")

    df["DATE"] = pd.to_datetime(df["DATE"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["DATE"]).sort_values("DATE").drop_duplicates(subset=["DATE"]).reset_index(drop=True)

    for col in ["OPEN", "HIGH", "LOW", "PREV_CLOSE", "LTP", "CLOSE", "VOLUME", "DELIVERY_PCT"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace({"-": np.nan, "": np.nan}),
                errors="coerce",
            )

    if "CLOSE" not in df.columns and "LTP" in df.columns:
        df["CLOSE"] = df["LTP"]
    if "PREV_CLOSE" not in df.columns and "CLOSE" in df.columns:
        df["PREV_CLOSE"] = df["CLOSE"].shift(1)
    elif "PREV_CLOSE" in df.columns and "CLOSE" in df.columns:
        df["PREV_CLOSE"] = df["PREV_CLOSE"].fillna(df["CLOSE"].shift(1))

    if "SYMBOL" in df.columns and df["SYMBOL"].notna().any():
        df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
    else:
        df["SYMBOL"] = "STOCK"

    return df


def read_upload(f):
    if f.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(f)
    return pd.read_csv(f)


def fmt_date(t):
    return pd.Timestamp(t).strftime("%d-%b-%Y")


st.title("Stock Research Assistant")
st.caption("For information only. This is not investment advice. It does not tell you to buy or sell.")

artifacts = load_artifacts()

st.write(
    "Upload one stock file (CSV or Excel, about 1 year) downloaded from the NSE website "
    "(Security-wise Price Volume data). The full analysis appears below."
)
file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
if file is None:
    st.stop()

try:
    df = normalize_nse_df(read_upload(file))
except Exception as e:
    st.error("This does not look like an NSE Security-wise file. Please upload the file downloaded from the NSE website.")
    st.caption(str(e))
    st.stop()

if df.empty or len(df) < 20:
    st.error("Not enough usable EQ trading rows in the uploaded file.")
    st.stop()

symbols = sorted(df["SYMBOL"].unique())
symbol = st.selectbox("Stock", symbols) if len(symbols) > 1 else symbols[0]
df = df[df["SYMBOL"] == symbol].sort_values("DATE").reset_index(drop=True)

feat_df = build_features_for_stock(df)
outlooks = predict_stock_outlooks(feat_df, artifacts)
full_risk = compute_risk_profile(feat_df)

first_d = fmt_date(feat_df["DATE"].min())
last_d = fmt_date(feat_df["DATE"].max())
last_close = float(feat_df["CLOSE"].iloc[-1])

one_m_df = filter_by_window(feat_df, "Last 1 month")
one_m_ret = (
    ((float(one_m_df["CLOSE"].iloc[-1]) / float(one_m_df["CLOSE"].iloc[0])) - 1.0) * 100.0
    if len(one_m_df) >= 2
    else 0.0
)

st.header(symbol)
st.caption(f"Data as of {last_d}  |  File covers {first_d} to {last_d} ({len(feat_df)} trading days)")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(f"Last close ({last_d})", f"₹{last_close:,.2f}")
c2.metric("Last 1 month", f"{one_m_ret:+.2f}%")
c3.metric("Risk level", full_risk["risk_level"], f"Score {full_risk['risk_score']}/100")
c4.metric("Trend", full_risk["trend"])
c5.metric("Price-swing alert (next 5 days)", f"{outlooks['outlook_1']['chance_pct']}%")

summary_md = (
    f"- **{symbol}** closed at **₹{last_close:,.2f}** on **{last_d}** ({first_d} to {last_d}, {len(feat_df)} trading days).\n"
    f"- Last 1 month move: **{one_m_ret:+.2f}%** | Trend: **{full_risk['trend']}**.\n"
    f"- Risk score: **{full_risk['risk_score']}/100 ({full_risk['risk_level']})** | Momentum: **{full_risk['momentum']:.0f}/100**.\n"
    f"- Price-swing alert (next 5 days, 2%+ move): **{outlooks['outlook_1']['chance_pct']}%**."
)
sum_lines = summary_lines(summary_md)

exec_left, exec_right = st.columns([8.7, 1.3], vertical_alignment="top")
with exec_left:
    st.subheader("Executive summary")
    st.markdown(summary_md)
with exec_right:
    download_button(
        {
            "title": f"{symbol}: Executive summary",
            "name": f"{symbol}_executive_summary",
            "frame": pd.DataFrame({"Summary": [t for _, t in sum_lines]}),
            "fig": partial(fig_text, f"{symbol} - Executive summary (data as of {last_d})", sum_lines),
        },
        "dl_summary",
    )

st.divider()
st.subheader("Choose your own time window")
st.caption(f"Charts and statistics below follow your choice. The snapshot and outlook above always use the full file, as of {last_d}.")

win_choice = st.radio(
    "Time window",
    ["Full file", "Last 6 months", "Last 3 months", "Last 1 month", "Custom"],
    horizontal=True,
)
min_dt, max_dt = feat_df["DATE"].min(), feat_df["DATE"].max()
c_start, c_end = min_dt.date(), max_dt.date()
if win_choice == "Custom":
    dc1, dc2 = st.columns(2)
    c_start = dc1.date_input("Start date", value=min_dt.date(), min_value=min_dt.date(), max_value=max_dt.date())
    c_end = dc2.date_input("End date", value=max_dt.date(), min_value=min_dt.date(), max_value=max_dt.date())

view = filter_by_window(feat_df, win_choice, c_start, c_end)
if view.empty:
    st.warning("No trading days in the selected window.")
    st.stop()

period_txt = f"{fmt_date(view['DATE'].min())} to {fmt_date(view['DATE'].max())}"
period_ret = ((float(view["CLOSE"].iloc[-1]) / float(view["CLOSE"].iloc[0])) - 1.0) * 100.0
st.info(f"Selected period: **{period_txt}** ({len(view)} trading days). Price change over this period: **{period_ret:+.2f}%**.")

z_info, z_in, z_out = st.columns([8.2, 0.9, 0.9], vertical_alignment="center")
with z_info:
    st.caption(f"Zoom level: {st.session_state.zoom_level}% (Price & returns, Monthly returns, Unusual trading days, Outlook and reliability)")
with z_in:
    if st.button("+", key="zoom_in_all", help="Zoom in target sections"):
        st.session_state.zoom_level = min(140, st.session_state.zoom_level + 10)
        st.rerun()
with z_out:
    if st.button("-", key="zoom_out_all", help="Zoom out target sections"):
        st.session_state.zoom_level = max(80, st.session_state.zoom_level - 10)
        st.rerun()

alt_p = view.rename(columns={"DATE": "date", "OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close", "VOLUME": "volume"})
price_data = alt_p[["date", "open", "high", "low", "close", "volume"]].copy()
price_data["date"] = price_data["date"].dt.strftime("%d-%b-%Y")
title_row(
    "Price and returns",
    {
        "title": f"{symbol}: Price chart ({period_txt})",
        "name": f"{symbol}_price",
        "frame": price_data,
        "fig": partial(fig_price, price_frame(alt_p, alt_p["date"].min(), alt_p["date"].max()), f"{symbol} - Price and averages ({period_txt})"),
    },
    "dl_price",
)
st.line_chart(alt_p.set_index("date")[["close", "SMA_20", "SMA_50"]], height=320)

head_col, pick_col, btn_col = st.columns([1.8, 5.5, 1.3], vertical_alignment="center")
with head_col:
    st.subheader("Monthly returns")
with pick_col:
    freq = st.radio("Show returns as", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True)
ret_info = compute_period_returns(view, freq=freq)
ret_tbl = ret_info["table_df"]
with btn_col:
    download_button(
        {
            "title": f"{symbol}: {freq} returns ({period_txt})",
            "name": f"{symbol}_{freq.lower()}_returns",
            "frame": ret_tbl,
            "fig": partial(fig_table, f"{symbol} - {freq} returns ({period_txt})", ret_tbl),
        },
        "dl_returns_chart",
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{freq} periods", ret_info["count"])
m2.metric("Periods with a gain", f"{ret_info['gain_pct']:.0f}%")
m3.metric("Best period", ret_info["best_val"], ret_info["best_label"])
m4.metric("Weakest period", ret_info["worst_val"], ret_info["worst_label"])

if not ret_info["chart_df"].empty:
    st.bar_chart(ret_info["chart_df"].set_index("Period")["Return (%)"], height=280)

win_risk = compute_risk_profile(view)
stats_df = pd.DataFrame(win_risk["table"])
title_row(
    "Risk profile for the selected period",
    {
        "title": f"{symbol}: Risk profile ({period_txt})",
        "name": f"{symbol}_risk_profile",
        "frame": stats_df,
        "fig": partial(fig_table, f"{symbol} - Risk profile ({period_txt})", stats_df),
    },
    "dl_stats",
)
st.dataframe(stats_df, use_container_width=True, hide_index=True)

dd = win_risk["drawdown_series"]
dd_idx = pd.to_datetime(dd.index)
dd_tbl = pd.DataFrame({"Date": dd_idx.strftime("%d-%b-%Y"), "Decline from period high (%)": np.round(dd.values, 2)})
title_row(
    "Decline from the period's highest close (%)",
    {
        "title": f"{symbol}: Decline from the period's highest close",
        "name": f"{symbol}_decline_from_high",
        "frame": dd_tbl,
        "fig": partial(fig_area, dd_idx, dd.values, f"{symbol} - Decline from the period's highest close ({period_txt})", "Decline (%)"),
    },
    "dl_decline",
    kind="sub",
)
st.area_chart(dd, height=300)

unusual_res = get_unusual_days(view)
u_full = unusual_res["full_df"]
u_tbl = unusual_res["table_df"]
title_row(
    "Unusual trading days in the selected period",
    {
        "title": f"{symbol}: Unusual trading days ({period_txt})",
        "name": f"{symbol}_unusual_days",
        "frame": u_tbl,
        "fig": partial(fig_table, f"{symbol} - Unusual trading days ({period_txt})", u_tbl),
    },
    "dl_unusual_charts",
)
st.caption("A day is unusual if trading volume was 2x normal or the price moved 3% or more. Red marks show these days.")
u1, u2 = st.columns(2)
u1.metric("Unusual days", unusual_res["count"])
u2.metric("Highest volume spike", f"{unusual_res['max_spike']:.1f}x normal", unusual_res["max_spike_date"])
st.line_chart(u_full.set_index("DATE")[["CLOSE"]], height=280)
st.bar_chart(u_full.set_index("DATE")[["VOLUME"]], height=220)
st.dataframe(u_tbl, use_container_width=True, hide_index=True)

o1 = outlooks["outlook_1"]
out_all = pd.DataFrame(
    [
        {"Metric": "Price-swing alert (next 5 days)", "Value": f"{o1['chance_pct']}%"},
        {"Metric": "Correct on unseen data", "Value": f"{o1['unseen_accuracy']:.1f}%"},
        {"Metric": "Benchmark (no-skill guess)", "Value": f"{o1['benchmark_accuracy']:.1f}%"},
        {"Metric": "Edge over benchmark", "Value": f"{o1['edge_pts']:+.1f} pts"},
    ]
)
title_row(
    "Outlook and reliability",
    {
        "title": f"{symbol}: Outlook and reliability (as of {last_d})",
        "name": f"{symbol}_outlook_reliability",
        "frame": out_all,
        "fig": partial(fig_table, f"{symbol} - Outlook and reliability (as of {last_d})", out_all),
    },
    "dl_outlook_all",
)
st.caption(f"Outlooks are as of {last_d}, the last date in your file.")
oc1, oc2, oc3, oc4 = st.columns(4)
oc1.metric("Chance now", f"{o1['chance_pct']}%")
oc2.metric("Correct on unseen data", f"{o1['unseen_accuracy']:.1f}%")
oc3.metric("Benchmark (no-skill guess)", f"{o1['benchmark_accuracy']:.1f}%")
oc4.metric("Edge over benchmark", f"{o1['edge_pts']:+.1f} pts")
for r in o1["reasons"]:
    st.markdown(f"- {r}")

CALC_ROWS = [
    ("Daily return", "(today's close ÷ previous close) − 1"),
    ("Weekly / Monthly return", "Change between the last close of one period and the last close of the previous period"),
    ("Price swings (annualised)", "Standard deviation of daily returns × √250"),
    ("Largest peak-to-trough decline", "Lowest value of (close ÷ highest close so far − 1)"),
    ("Loss on a bad day (1 in 20)", "The 5th lowest out of every 100 daily returns"),
    ("Trend", "Uptrend if price is above the 50-day average and the 20-day average is above the 50-day average; Downtrend if both are below"),
    ("Momentum reading", "14-day average gain compared with 14-day average loss, scaled 0 to 100"),
    ("Unusual day", "Volume at least 2x its 20-day average, or a price move of 3% or more"),
]
calc_tbl = pd.DataFrame(CALC_ROWS, columns=["Number", "How it is calculated"])
calc_col, calc_btn = st.columns([8.7, 1.3], vertical_alignment="center")
with calc_col:
    with st.expander("How these numbers are calculated"):
        st.table(calc_tbl)
with calc_btn:
    download_button(
        {
            "title": f"{symbol}: How these numbers are calculated",
            "name": f"{symbol}_how_calculated",
            "frame": calc_tbl,
            "fig": partial(fig_table, "How these numbers are calculated", calc_tbl, [0.28, 0.72]),
        },
        "dl_calc",
    )