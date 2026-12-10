import io
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.ticker import FuncFormatter

GREEN, RED, GREY, CHARCOAL = "#2e7d32", "#c62828", "#90a4ae", "#1e293b"
NOTE = "For information only. This is not investment advice."


def summary_lines(md):
    """Summary text -> list of (level, text) without markdown marks."""
    out = []
    for raw in md.split("\n"):
        if not raw.strip():
            continue
        level = 2 if raw.startswith("    - ") else 1
        out.append((level, re.sub(r"^-\s+", "", raw.strip()).replace("**", "")))
    return out


def price_frame(df, start, end):
    d = df.sort_values("date").copy()
    d["20-day average"] = d["close"].rolling(20).mean()
    d["50-day average"] = d["close"].rolling(50).mean()
    d = d.rename(columns={"close": "Price"})
    return d[(d["date"] >= start) & (d["date"] <= end)]


def _finish(fig):
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_price(d, title):
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(d["date"], d["Price"], color=RED, linewidth=1.4, label="Price")
    ax.plot(d["date"], d["20-day average"], color=CHARCOAL, linewidth=1.2, label="20-day average")
    ax.plot(d["date"], d["50-day average"], color=GREY, linewidth=1.2, label="50-day average")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="black")
    ax.set_ylabel("Price (₹)", color="black")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    return _finish(fig)


def fig_returns(rf, freq, title):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    width = {"Daily": 0.8, "Weekly": 4, "Monthly": 20}[freq]
    colors = [GREEN if v > 0 else RED for v in rf["ret"]]
    ax.bar(rf["date"], rf["ret"], color=colors, width=width)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="black")
    ax.set_ylabel("Return (%)", color="black")
    ax.grid(alpha=0.25, axis="y")
    return _finish(fig)


def fig_area(x, y, title, ylabel):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.fill_between(x, y, 0, color=CHARCOAL, alpha=0.85)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="black")
    ax.set_ylabel(ylabel, color="black")
    ax.grid(alpha=0.25)
    return _finish(fig)


def fig_line(x, y, title, ylabel):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(x, y, color=CHARCOAL, linewidth=1.6)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="black")
    ax.set_ylabel(ylabel, color="black")
    ax.grid(alpha=0.25)
    return _finish(fig)


def fig_hist(centers, counts, title):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.bar(centers, counts, width=(centers[1] - centers[0]) * 0.85, color=CHARCOAL)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="black")
    ax.set_xlabel("Daily move (%)", color="black")
    ax.set_ylabel("Number of days", color="black")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    return fig


def fig_unusual(d, title):
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    fig.patch.set_facecolor("white")
    a1.set_facecolor("white")
    a2.set_facecolor("white")
    a1.plot(d["date"], d["close"], color=CHARCOAL, linewidth=1.3)
    hits = d[d["unusual"]]
    if not hits.empty:
        a1.scatter(hits["date"], hits["close"], color=RED, s=35, zorder=3, label="Unusual day")
        a1.legend(frameon=False)
    a1.set_title(title, loc="left", fontsize=14, fontweight="bold", color="black")
    a1.set_ylabel("Price (₹)", color="black")
    a1.grid(alpha=0.25)
    colors = [RED if f == 1 else GREY for f in d["flag"]]
    a2.bar(d["date"], d["volume"], color=colors, width=0.8)
    a2.set_ylabel("Shares traded", color="black")
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a2.grid(alpha=0.25, axis="y")
    return _finish(fig)


def fig_text(title, lines):
    wrapped = []
    for level, text in lines:
        indent = "      " if level == 2 else ""
        bullet = "•  " if level == 1 else "–  "
        parts = textwrap.wrap(
            text, 105, initial_indent=indent + bullet, subsequent_indent=indent + "   "
        )
        wrapped.extend(parts or [indent + bullet])
    line_h = 0.26
    fig_h = 1.4 + line_h * len(wrapped)
    fig = plt.figure(figsize=(11, fig_h))
    fig.patch.set_facecolor("white")
    fig.text(0.03, 1 - 0.5 / fig_h, title, fontsize=14, fontweight="bold", va="center", color="black")
    y = 1 - 1.0 / fig_h
    for ln in wrapped:
        fig.text(0.03, y, ln, fontsize=10, va="top", color="black")
        y -= line_h / fig_h
    return fig


def fig_table(title, frame, fracs=None, max_rows=60):
    if frame is None or frame.empty:
        return fig_text(title, [(1, "No data in this period.")])
    if len(frame) > max_rows:
        frame = frame.head(max_rows)
        title = f"{title} (first {max_rows} rows; use CSV for all)"

    ncol = len(frame.columns)
    if fracs is None:
        fracs = {2: [0.5, 0.5], 3: [0.28, 0.24, 0.48], 4: [0.4, 0.2, 0.2, 0.2]}.get(
            ncol, [1 / ncol] * ncol
        )
    table_w = 10.6
    cells = []
    for _, row in frame.iterrows():
        cells.append(
            [
                "\n".join(textwrap.wrap(str(v), max(8, int(table_w * f * 13)))) or str(v)
                for v, f in zip(row, fracs)
            ]
        )

    line_h, pad, header_h = 0.19, 0.14, 0.36
    row_h = [max(c.count("\n") + 1 for c in r) * line_h + pad for r in cells]
    axes_h = header_h + sum(row_h)
    top, bottom = 0.8, 0.5
    fig_h = axes_h + top + bottom

    fig = plt.figure(figsize=(11, fig_h))
    fig.patch.set_facecolor("white")
    fig.text(0.02, 1 - 0.4 / fig_h, title, fontsize=14, fontweight="bold", va="center", color="black")
    ax = fig.add_axes([0.02, bottom / fig_h, 0.96, axes_h / fig_h])
    ax.axis("off")
    tbl = ax.table(
        cellText=cells,
        colLabels=list(frame.columns),
        cellLoc="left",
        colWidths=fracs,
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_height(header_h if r == 0 else row_h[r - 1])
        cell.set_edgecolor("#d0d4da")
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor(CHARCOAL)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f8fafc")
        else:
            cell.set_facecolor("white")
    return fig


def fig_bytes(fig, fmt):
    fig.text(0.02, -0.03, NOTE, fontsize=8, color="#475569")
    buf = io.BytesIO()
    if fmt == "PNG":
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(buf, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


@st.dialog("Download")
def download_dialog(spec):
    st.markdown(f"**{spec['title']}**")
    choice = st.radio("Choose a format", ["CSV", "PDF", "PNG"], horizontal=True)
    try:
        if choice == "CSV":
            data = spec["frame"].to_csv(index=False).encode("utf-8-sig")
            mime, ext = "text/csv", "csv"
        elif choice == "PDF":
            data = fig_bytes(spec["fig"](), "PDF")
            mime, ext = "application/pdf", "pdf"
        else:
            data = fig_bytes(spec["fig"](), "PNG")
            mime, ext = "image/png", "png"
    except Exception as e:
        st.error("Could not create this file.")
        st.caption(str(e))
        return
    clicked = st.download_button(
        f"Download {choice}", data, file_name=f"{spec['name']}.{ext}", mime=mime
    )
    if clicked:
        st.rerun()


def download_button(spec, key):
    """Icon-only download button with no DL text."""
    if spec is None:
        return
    if st.button("\u00a0", key=key, help=f"Download {spec['title']}"):
        download_dialog(spec)


def title_row(title, spec, key, kind="section"):
    """A heading on the left and its icon-only Download button on the right."""
    left, right = st.columns([6, 1.3], vertical_alignment="center")
    with left:
        if kind == "section":
            st.subheader(title)
        else:
            st.markdown(f"**{title}**")
    with right:
        download_button(spec, key)