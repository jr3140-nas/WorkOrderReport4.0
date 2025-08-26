# Work Order Reporting App (Streamlit)
# Implements requested column width changes and new CostCenter ("CC") column.
# - "Work Order #" width = 50 px
# - "Sum of Hours" width = 50 px
# - New "CC" column (abbr for CostCenter) width = 45 px, placed between Type and Description
# - CC is extracted from Excel column N; data starts at row 4 (header row = 4).

from __future__ import annotations

import io
from typing import Any, Dict, List, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ====== UI ======
st.set_page_config(page_title="Work Order Reporting App", layout="wide")
st.title("Work Order Reporting App")

with st.sidebar:
    st.markdown("### Upload inputs")
    time_file = st.file_uploader("Upload time/work order export (Excel)", type=["xlsx", "xls"])
    st.caption("• The sheet must have headers on **row 4** (1-indexed) and **CostCenter** data in **column N**.\n"
               "• This app will normalize columns and compute aggregates.")

    selected_label = st.text_input("Report label (e.g., Production Date)", value="Latest Upload")
    sort_option = st.selectbox("Sort detail by", ["Work Order # (desc)", "Name (A→Z)"], index=0)

# ====== Helpers ======
TYPE_MAP = {
    "1": "Break In",
    "2": "Maintenance Order",
    "3": "Urgent Corrective",
    "4": "Emergency Order",
    "5": "PM Restore/Replace",
    "6": "PM Inspection",
    "7": "Follow Up Maintenance Order",
    "8": "Project",
}

_TYPE_COLORS = {
    "Break In": "#d62728",
    "Maintenance Order": "#1f77b4",
    "Urgent Corrective": "#ff7f0e",
    "Emergency Order": "#d62728",
    "PM Restore/Replace": "#2ca02c",
    "PM Inspection": "#2ca02c",
    "Follow Up Maintenance Order": "#d4c720",
    "Project": "#9467bd",
}

def _clean_code(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if s == "" or s.lower() == "nan":
        return None
    if s.endswith(".0"):
        s = s[:-2]
    return s

def _map_type(value):
    key = _clean_code(value)
    if key is None:
        return pd.NA
    out = TYPE_MAP.get(key, key)
    if isinstance(out, str) and out.strip().lower() == "inspection maintenance order":
        return "PM Inspection"
    return out

def _ensure_cost_center(df_raw: pd.DataFrame) -> pd.Series:
    """
    Return a Series for CostCenter by reading column N from the underlying Excel.
    We rely on the fact the file is read with header at row 4 (index 3) so pandas
    assigns proper column names. If column 'CostCenter' exists, use it; otherwise
    create it from the 14th column by position (N).
    """
    # Primary: if a 'CostCenter' (any case) exists, use it
    for col in df_raw.columns:
        if str(col).strip().lower() in ("costcenter", "cost center", "cost_centre", "costcentre", "cc"):
            return df_raw[col].astype(str).str.strip()
    # Fallback: extract by position (Excel col N = 14th -> zero-based 13)
    if df_raw.shape[1] >= 14:
        s = df_raw.iloc[:, 13]  # position-based
        return s.astype(str).str.strip()
    # If not present, return empty
    return pd.Series([pd.NA] * len(df_raw))

def _normalize_time_df(xls_bytes: bytes) -> pd.DataFrame:
    """
    Read the uploaded Excel and normalize to required columns:
      Name, Work Order #, Sum of Hours, Type, Description, Problem, CostCenter (as 'CC')
    Assumptions:
      - Header row is row 4 (1-indexed) => pandas header=3
      - CostCenter is column N (14th), data rows start at same row as others
    """
    # Read the first sheet by default, header at row 4 (index 3)
    df = pd.read_excel(io.BytesIO(xls_bytes), header=3, dtype=str, engine="openpyxl")
    # Best-effort trim
    df.columns = [str(c).strip() for c in df.columns]

    # Name
    if "Name" not in df.columns:
        # try common alternates
        for alt in ["Employee", "Technician", "Worker", "Person"]:
            if alt in df.columns:
                df["Name"] = df[alt]
                break
        else:
            df["Name"] = pd.NA

    # Hours -> "Sum of Hours"
    hours_col = None
    for cand in ["Sum of Hours", "Hours", "Total Hours", "Hrs"]:
        if cand in df.columns:
            hours_col = cand
            break
    if hours_col is None:
        df["Sum of Hours"] = pd.NA
    else:
        df["Sum of Hours"] = pd.to_numeric(df[hours_col], errors="coerce").fillna(0.0)

    # Work Order #
    if "Work Order #" in df.columns:
        base_wo = df["Work Order #"]
    else:
        for cand in ["Work Order Number", "OrderNumber", "WO Number", "WorkOrderNumber", "WO"]:
            if cand in df.columns:
                base_wo = df[cand]
                break
        else:
            base_wo = pd.Series([pd.NA] * len(df))
    df["Work Order #"] = base_wo.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    # Type mapping (if a code column exists)
    type_src = None
    for cand in ["Type", "Work Order Type", "Type Code", "WO Type", "TypeCode"]:
        if cand in df.columns:
            type_src = cand
            break
    if type_src is not None:
        df["Type"] = df[type_src].map(_map_type)
    else:
        df["Type"] = pd.NA

    # Description & Problem (optional in many exports)
    if "Description" not in df.columns:
        df["Description"] = pd.NA
    if "Problem" not in df.columns:
        df["Problem"] = pd.NA

    # CostCenter -> "CC" (from column N or preexisting)
    df["CC"] = _ensure_cost_center(df)

    # Final column subset + ordering (we keep extras for detail but prefer these first)
    preferred = ["Name", "Work Order #", "Sum of Hours", "Type", "CC", "Description", "Problem"]
    # Ensure all exist
    for col in preferred:
        if col not in df.columns:
            df[col] = pd.NA
    # Reorder
    df = df[preferred + [c for c in df.columns if c not in preferred]]

    # Clean types
    df["Name"] = df["Name"].astype(str).str.strip()
    df["Type"] = df["Type"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str)
    df["Problem"] = df["Problem"].astype(str)
    df["CC"] = df["CC"].astype(str).str.strip()

    return df

def prepare_report_data(time_df: pd.DataFrame) -> Dict[str, Any]:
    """Prepare aggregates and groupings for the dashboard."""
    df = time_df.copy()

    # numeric hours
    df["Sum of Hours"] = pd.to_numeric(df["Sum of Hours"], errors="coerce").fillna(0.0)

    # Group by craft Type
    agg = (
        df.groupby("Type", dropna=False)["Sum of Hours"]
          .sum()
          .reset_index()
          .rename(columns={"Sum of Hours": "hours"})
          .sort_values("hours", ascending=False)
    )
    total = float(agg["hours"].sum())
    if total <= 0:
        total = 0.0
    agg["percent"] = np.where(total > 0, (agg["hours"] / total) * 100.0, 0.0)

    # For simplicity, group detail by an inferred "Craft Description" if it exists; otherwise single group
    if "Craft Description" in df.columns:
        groups = []
        for craft_name, part in df.groupby("Craft Description", dropna=False):
            groups.append((str(craft_name), {"detail": part.copy()}))
    else:
        groups = [("All Crafts", {"detail": df})]

    return {"summary": agg, "groups": groups, "full_detail": df, "total": total}

def _style_types(df: pd.DataFrame):
    if df is None or df.empty or "Type" not in df.columns:
        return df
    def _style_cell(v):
        color = _TYPE_COLORS.get(str(v), None)
        return f"background-color: {color}; color: white; font-weight: 600;" if color else ""
    try:
        return df.style.applymap(_style_cell, subset=["Type"])
    except Exception:
        return df

def _craft_dashboard_block(df_detail: pd.DataFrame) -> None:
    if df_detail is None or df_detail.empty:
        return

    df = df_detail.copy()
    df["Sum of Hours"] = pd.to_numeric(df["Sum of Hours"], errors="coerce").fillna(0.0)
    agg = (
        df.groupby("Type", dropna=False)["Sum of Hours"]
          .sum()
          .reset_index()
          .rename(columns={"Sum of Hours": "hours"})
          .sort_values("hours", ascending=False)
    )
    total = float(agg["hours"].sum())
    if total <= 0:
        total = 0.0
    agg["percent"] = np.where(total > 0, (agg["hours"] / total) * 100.0, 0.0)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Hours", f"{total:,.2f}")
    top_type = agg.iloc[0]["Type"] if not agg.empty else "-"
    top_pct = agg.iloc[0]["percent"] if not agg.empty else 0.0
    c2.metric("Top Type", f"{top_type}")
    c3.metric("% in Top Type", f"{top_pct:.1f}%")

    base = alt.Chart(agg).encode(
        x=alt.X("Type:N", sort="-y", title="Work Order Type",
                scale=alt.Scale(paddingInner=0.3, paddingOuter=0.2)),
        tooltip=[alt.Tooltip("Type:N"), alt.Tooltip("hours:Q", format=".2f")],
    )
    color_scale = alt.Scale(domain=list(_TYPE_COLORS.keys()), range=list(_TYPE_COLORS.values()))
    st.caption("Hours by Work Order Type")
    chart = base.mark_bar(size=50).encode(
        y=alt.Y("hours:Q", title="Hours"),
        color=alt.Color("Type:N", scale=color_scale),
    )
    chart_col, _ = st.columns([3, 1])
    chart_col.altair_chart(chart, use_container_width=True)

    # Breakdown (hours, formatted as strings for left alignment)
    breakdown_df = agg[["Type", "hours"]].copy()
    breakdown_df["Hours"] = breakdown_df["hours"].astype(float).map(lambda x: f"{x:.2f}")
    breakdown_df = breakdown_df[["Type", "Hours"]]
    st.caption("Breakdown (Hours)")
    tbl_col, _ = st.columns([3, 5])
    tbl_col.dataframe(breakdown_df, use_container_width=True, hide_index=True)

def _auto_height(df: pd.DataFrame, row_height: int = 28, max_height: int = 560) -> int:
    rows = min(len(df) + 1, max_height // row_height)  # + header row
    return max(200, rows * row_height)

# ====== Main ======
if time_file is None:
    st.info("Upload an Excel export to begin. Header row must be row 4; CostCenter in column N.")
    st.stop()

time_bytes = time_file.read()
detail_df = _normalize_time_df(time_bytes)
report = prepare_report_data(detail_df)

st.markdown(f"### Report for {selected_label}")

# --- Column configuration (implements requested widths) ---
col_cfg = {
    "Name": st.column_config.TextColumn("Name", width=200),
    "Work Order #": st.column_config.TextColumn("Work Order #", width=50),  # was 90 -> 50
    "Sum of Hours": st.column_config.NumberColumn("Sum of Hours", format="%.2f", width=50),  # was 90 -> 50
    "Type": st.column_config.TextColumn("Type", width=200),
    "CC": st.column_config.TextColumn("CC", width=45),  # New CostCenter column (abbr), between Type and Description
    "Description": st.column_config.TextColumn("Description", width=165),
    "Problem": st.column_config.TextColumn("Problem", width=555),
}

for craft_name, payload in report["groups"]:
    st.markdown(f"#### {craft_name}")
    df_detail = payload["detail"].copy()

    # Sorting choice
    if sort_option.startswith("Name"):
        df_display = df_detail.sort_values(by="Name", ascending=True, na_position="last")
    else:
        # sort by Work Order # desc (numeric when possible)
        df_display = df_detail.copy()
        with pd.option_context('mode.chained_assignment', None):
            df_display["__wo_num__"] = pd.to_numeric(df_display["Work Order #"], errors="coerce")
        df_display = df_display.sort_values(by="__wo_num__", ascending=False, na_position="last").drop(columns="__wo_num__", errors="ignore")

    # Show dashboard block
    _craft_dashboard_block(df_detail)

    # Reorder to ensure CC is between Type and Description
    desired_order = ["Name", "Work Order #", "Sum of Hours", "Type", "CC", "Description", "Problem"]
    others = [c for c in df_display.columns if c not in desired_order]
    df_display = df_display[desired_order + others]

    st.dataframe(
        _style_types(df_display[desired_order]),
        use_container_width=True,
        hide_index=True,
        height=_auto_height(df_display),
        column_config=col_cfg,
    )
    st.markdown("---")

# CSV export
if not report["full_detail"].empty:
    csv_bytes = report["full_detail"].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered detail (CSV)",
        data=csv_bytes,
        file_name=f"workorder_detail_{selected_label.replace('/', '-')}.csv",
        mime="text/csv",
    )
