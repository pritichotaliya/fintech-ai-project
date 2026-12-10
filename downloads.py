import io
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def _fig_to_png(fig_fn) -> bytes:
    fig = fig_fn()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def download_button(spec: dict | None, key: str) -> None:
    """Render a Download menu offering PNG chart/report and CSV table exports."""
    if spec is None:
        return

    name = spec["name"]
    frame = spec.get("frame")
    fig_fn = spec.get("fig")

    with st.popover("Download", use_container_width=True):
        if fig_fn is not None:
            st.download_button(
                "Download PNG",
                data=_fig_to_png(fig_fn),
                file_name=f"{name}.png",
                mime="image/png",
                key=f"{key}_png",
                use_container_width=True,
            )
        if frame is not None and not frame.empty:
            st.download_button(
                "Download CSV",
                data=frame.to_csv(index=False).encode("utf-8"),
                file_name=f"{name}.csv",
                mime="text/csv",
                key=f"{key}_csv",
                use_container_width=True,
            )


def title_row(heading: str, spec: dict | None, key: str, kind: str = "section") -> None:
    """Render a heading aligned with a right-side Download button."""
    left, right = st.columns([6, 1.3], vertical_alignment="center")
    with left:
        if kind == "sub":
            st.markdown(f"#### {heading}")
        else:
            st.subheader(heading)
    with right:
        download_button(spec, key)


def summary_lines(summary_md: str) -> list[tuple[str, str]]:
    """Convert Markdown summary text into clean (kind, line) tuples."""
    lines = []
    for raw in summary_md.splitlines():
        line = raw.strip()
        if not line:
            continue
        kind = "bullet" if line.startswith(("- ", "* ")) else "text"
        if kind == "bullet":
            line = line[2:].strip()
        clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        lines.append((kind, clean))
    return lines


def price_frame(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Prepare price and moving averages for matplotlib export."""
    d = df.sort_values("date").copy()
    d["date"] = pd.to_datetime(d["date"])
    d["sma20"] = d["close"].rolling(20).mean()
    d["sma50"] = d["close"].rolling(50).mean()
    return d[(d["date"] >= start) & (d["date"] <= end)][
        ["date", "close", "sma20", "sma50"]
    ].reset_index(drop=True)


def fig_text(title: str, sum_lines: list[tuple[str, str]]):
    wrapped = []
    for kind, text in sum_lines:
        prefix = "• " if kind == "bullet" else ""
        chunks = textwrap.wrap(prefix + text, width=92, subsequent_indent="  " if kind == "bullet" else "")
        wrapped.extend(chunks)
        wrapped.append("")

    fig_h = max(3.5, 1.4 + 0.28 * len(wrapped))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.axis("off")
    ax.text(0.01, 0.96, title, fontsize=13, fontweight="bold", va="top", color="#0f172a")
    ax.text(0.01, 0.86, "\n".join(wrapped), fontsize=10.5, va="top", color="#1e293b", linespacing=1.45)
    fig.tight_layout()
    return fig


def fig_price(pframe: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pframe["date"], pframe["close"], label="Close", color="#1d4ed8", linewidth=1.8)
    if pframe["sma20"].notna().any():
        ax.plot(pframe["date"], pframe["sma20"], label="20-day avg", color="#f59e0b", linewidth=1.3)
    if pframe["sma50"].notna().any():
        ax.plot(pframe["date"], pframe["sma50"], label="50-day avg", color="#10b981", linewidth=1.3)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Price (₹)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_returns(rf: pd.DataFrame, freq: str, title: str):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    colors = np.where(rf["ret"] >= 0, "#16a34a", "#dc2626")
    width = 18 if freq == "Monthly" else (4 if freq == "Weekly" else 1)
    ax.bar(rf["date"], rf["ret"], color=colors, width=width)
    ax.axhline(0, color="#64748b", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(f"{freq} return (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_area(dates, values, title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.fill_between(dates, values, 0, color="#ef4444", alpha=0.25)
    ax.plot(dates, values, color="#dc2626", linewidth=1.4)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_line(dates, values, title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(dates, values, color="#2563eb", linewidth=1.6)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_hist(centers, counts, title: str):
    fig, ax = plt.subplots(figsize=(10, 4.0))
    width = (centers[1] - centers[0]) * 0.85 if len(centers) > 1 else 0.5
    ax.bar(centers, counts, width=width, color="#3b82f6", edgecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Daily move (%)")
    ax.set_ylabel("Number of days")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def fig_unusual(fxw: pd.DataFrame, title: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(fxw["date"], fxw["close"], color="#2563eb", linewidth=1.6, label="Close")
    hits = fxw[fxw["unusual"]]
    if not hits.empty:
        ax1.scatter(hits["date"], hits["close"], color="#dc2626", s=36, zorder=5, label="Unusual day")
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.set_ylabel("Close (₹)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    vol_colors = np.where(fxw["unusual"], "#dc2626", "#94a3b8")
    ax2.bar(fxw["date"], fxw["volume"], color=vol_colors)
    ax2.set_ylabel("Shares traded")
    ax2.grid(axis="y", alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_table(title: str, tbl_df: pd.DataFrame, col_widths: list[float] | None = None):
    n_rows, n_cols = tbl_df.shape
    fig_h = max(3.0, 1.1 + 0.36 * (n_rows + 1))
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, loc="left")

    widths = col_widths if (col_widths and len(col_widths) == n_cols) else [1.0 / max(n_cols, 1)] * n_cols
    cell_text = []
    for _, row in tbl_df.iterrows():
        cell_text.append([
            "\n".join(textwrap.wrap(str(val), width=max(16, int(w * 110))))
            for val, w in zip(row.values, widths)
        ])

    table = ax.table(
        cellText=cell_text,
        colLabels=[str(c) for c in tbl_df.columns],
        colWidths=widths,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold", color="#0f172a")
        else:
            cell.set_facecolor("#f8fafc" if r % 2 == 0 else "white")

    fig.tight_layout()
    return fig
