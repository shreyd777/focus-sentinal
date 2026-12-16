from pathlib import Path
import sqlite3
import altair as alt
import pandas as pd
import streamlit as st

DB_PATH = Path("data/telemetry.db")

st.set_page_config(
    page_title="Focus & Posture Sentinel",
    page_icon="🎯",
    layout="wide",
)

st.title("Focus & Posture Sentinel")
st.caption("Local edge-CV posture telemetry & session analytics")


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


@st.cache_data(ttl=5)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(str(DB_PATH))
    sessions_df = pd.read_sql_query(
        "SELECT * FROM sessions ORDER BY started_at DESC", conn
    )
    events_df = pd.read_sql_query(
        "SELECT * FROM posture_events ORDER BY id ASC", conn
    )
    conn.close()
    return sessions_df, events_df


if not DB_PATH.exists():
    st.info(
        "No telemetry database found yet. Run `python main.py` or `python main.py --headless` "
        "for a minute to record your first session, then refresh this page."
    )
    st.stop()

sessions_df, events_df = load_data()

if events_df.empty:
    st.warning("Database initialized, but no posture events have been logged yet.")
    st.stop()

# Sidebar session filter & live refresh
with st.sidebar:
    st.header("Session Filter")
    if st.button("Refresh Telemetry", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    session_options = ["All Sessions"] + [
        f"{row['started_at']} ({row['mode']}) — {row['session_id']}"
        for _, row in sessions_df.iterrows()
    ]
    selected = st.selectbox("Select Session", session_options)

if selected != "All Sessions":
    chosen_id = selected.split(" — ")[-1]
    filtered = events_df[events_df["session_id"] == chosen_id].copy()
else:
    filtered = events_df.copy()

# Core time aggregations
tracked_states = ["FOCUSED", "DRIFTING", "ALERT"]
active_df = filtered[filtered["status"].isin(tracked_states)]

focused_sec = filtered.loc[filtered["status"] == "FOCUSED", "duration_sec"].sum()
drifting_sec = filtered.loc[filtered["status"] == "DRIFTING", "duration_sec"].sum()
alert_sec = filtered.loc[filtered["status"] == "ALERT", "duration_sec"].sum()
total_active_sec = active_df["duration_sec"].sum()

focus_score = (focused_sec / total_active_sec * 100.0) if total_active_sec > 0 else 0.0
longest_streak = (
    filtered.loc[filtered["status"] == "FOCUSED", "duration_sec"].max()
    if not filtered[filtered["status"] == "FOCUSED"].empty
    else 0.0
)
alert_count = int((filtered["status"] == "ALERT").sum())

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Focus Score", f"{focus_score:.1f}%")
c2.metric("Active Desk Time", format_duration(total_active_sec))
c3.metric("Longest Focus Streak", format_duration(longest_streak))
c4.metric("Slouch Alerts", f"{alert_count}")

st.divider()

# Middle Charts Row
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Time by Posture State")
    state_summary = (
        filtered[filtered["status"].isin(["FOCUSED", "DRIFTING", "ALERT", "AWAY"])]
        .groupby("status", as_index=False)["duration_sec"]
        .sum()
    )
    state_summary["minutes"] = (state_summary["duration_sec"] / 60.0).round(2)

    palette = alt.Scale(
        domain=["FOCUSED", "DRIFTING", "ALERT", "AWAY"],
        range=["#3fb950", "#d29922", "#f85149", "#6e7681"],
    )

    bar_chart = (
        alt.Chart(state_summary)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("status:N", title="State", sort=["FOCUSED", "DRIFTING", "ALERT", "AWAY"]),
            y=alt.Y("minutes:Q", title="Duration (Minutes)"),
            color=alt.Color("status:N", scale=palette, legend=None),
            tooltip=["status", "minutes"],
        )
        .properties(height=300)
    )
    st.altair_chart(bar_chart, use_container_width=True)

with right_col:
    st.subheader("Focus Ratio by Hour of Day")
    if not active_df.empty:
        hourly = active_df.copy()
        hourly["hour"] = pd.to_datetime(hourly["start_ts"]).dt.hour
        hourly["focused_sec"] = hourly["duration_sec"].where(hourly["status"] == "FOCUSED", 0.0)

        grouped = hourly.groupby("hour", as_index=False).agg(
            focused=("focused_sec", "sum"),
            total=("duration_sec", "sum"),
        )
        grouped["focus_pct"] = (grouped["focused"] / grouped["total"] * 100.0).round(1)
        grouped["hour_label"] = grouped["hour"].apply(lambda h: f"{h:02d}:00")

        hour_chart = (
            alt.Chart(grouped)
            .mark_line(point=True, color="#58a6ff")
            .encode(
                x=alt.X("hour_label:N", title="Hour"),
                y=alt.Y("focus_pct:Q", title="Focus %", scale=alt.Scale(domain=[0, 100])),
                tooltip=["hour_label", "focus_pct"],
            )
            .properties(height=300)
        )
        st.altair_chart(hour_chart, use_container_width=True)
    else:
        st.info("Not enough active posture data to plot hourly trends yet.")

# Bottom Event Log
st.subheader("Recent Posture Transitions")
display_df = filtered[
    ["session_id", "start_ts", "status", "duration_sec", "vertical_ratio", "shoulder_tilt_deg"]
].tail(25).iloc[::-1]
st.dataframe(display_df, use_container_width=True, hide_index=True)