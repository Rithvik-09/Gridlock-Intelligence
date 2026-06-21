"""
GridLock Intelligence — Parking-Induced Congestion Detection & Enforcement Prioritization
Flipkart Gridlock Hackathon 2.0 — Round 2 Prototype

Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ---------------------------------------------------------------------------
# Page config & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GridLock Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIER_COLORS = {
    "Critical": "#DC2626",
    "High": "#F59E0B",
    "Moderate": "#3B82F6",
    "Low": "#10B981",
}

CUSTOM_CSS = """
<style>
    .stApp { background-color: #0F1320; }
    section[data-testid="stSidebar"] { background-color: #1A1F2E; }
    h1, h2, h3 { color: #F4F1EA !important; font-family: 'Helvetica Neue', sans-serif; letter-spacing: -0.02em; }
    p, li, span, label, div { color: #C9CDD9; }
    .metric-card {
        background: linear-gradient(135deg, #1A1F2E 0%, #232A3D 100%);
        border: 1px solid #2D3548;
        border-radius: 10px;
        padding: 18px 20px;
    }
    .tier-badge {
        display: inline-block; padding: 3px 10px; border-radius: 4px;
        font-weight: 600; font-size: 0.78rem; letter-spacing: 0.03em;
    }
    div[data-testid="stMetricValue"] { color: #F4F1EA; }
    div[data-testid="stMetricLabel"] { color: #8B92A8; }
    .stTabs [data-baseweb="tab"] { color: #8B92A8; font-weight: 500; }
    .stTabs [aria-selected="true"] { color: #F4F1EA !important; }
    hr { border-color: #2D3548; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    hotspots = pd.read_csv("dashboard_hotspots.csv")
    forecast = pd.read_csv("dashboard_forecast.csv")
    violations = pd.read_csv("dashboard_violations.csv", parse_dates=["created_datetime"])
    return hotspots, forecast, violations


hotspots, forecast, violations = load_data()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🚦 GridLock Intelligence")
st.sidebar.markdown("*AI-driven parking congestion detection*")
st.sidebar.markdown("---")

stations = ["All Stations"] + sorted(hotspots["police_station"].dropna().unique().tolist())
selected_station = st.sidebar.selectbox("Police Station / Jurisdiction", stations)

tiers = st.sidebar.multiselect(
    "Priority Tier",
    options=["Critical", "High", "Moderate", "Low"],
    default=["Critical", "High", "Moderate", "Low"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**: Jan–May 2024 violations, Bengaluru Traffic Police")
st.sidebar.markdown(f"**Hotspots detected**: {len(hotspots):,}")
st.sidebar.markdown(f"**Total violations analyzed**: {len(violations):,}")

# Apply filters
filtered = hotspots[hotspots["priority_tier"].isin(tiers)]
if selected_station != "All Stations":
    filtered = filtered[filtered["police_station"] == selected_station]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Parking-Induced Congestion Intelligence")
st.markdown(
    "Detecting illegal parking hotspots and quantifying their impact on traffic flow "
    "to enable **targeted, proactive enforcement** — instead of reactive patrols."
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Top metrics
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Total Hotspots", f"{len(hotspots):,}", help="DBSCAN-clustered violation zones")
with c2:
    n_critical = (hotspots["priority_tier"] == "Critical").sum()
    st.metric("Critical Priority Zones", f"{n_critical}", help="Top 10% by Congestion Impact Score")
with c3:
    total_violations = int(hotspots["n_violations"].sum())
    st.metric("Total Violations (clustered)", f"{total_violations:,}")
with c4:
    avg_cis = hotspots["CIS"].mean()
    st.metric("Avg Congestion Impact Score", f"{avg_cis:.1f} / 100")

st.markdown("###")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Hotspot Map", "📋 Patrol Priority List", "📈 Forecast", "🔍 Hotspot Deep-Dive"])

# ============================== TAB 1: MAP ==================================
with tab1:
    st.subheader("Congestion Hotspot Map")
    st.caption("Bubble size = violation volume · Color = priority tier (Congestion Impact Score)")

    fig = px.scatter_mapbox(
        filtered,
        lat="centroid_lat", lon="centroid_lon",
        size="n_violations", color="priority_tier",
        color_discrete_map=TIER_COLORS,
        size_max=35, zoom=10.3,
        hover_name="junction_name",
        hover_data={
            "police_station": True, "n_violations": True, "CIS": ":.1f",
            "centroid_lat": False, "centroid_lon": False, "priority_tier": False,
        },
        category_orders={"priority_tier": ["Critical", "High", "Moderate", "Low"]},
    )
    fig.update_layout(
        mapbox_style="carto-darkmatter",
        margin=dict(l=0, r=0, t=0, b=0),
        height=560,
        paper_bgcolor="#0F1320",
        legend=dict(font=dict(color="#C9CDD9"), bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Violations by Vehicle Type**")
        vt = violations["vehicle_type"].value_counts().head(8).reset_index()
        vt.columns = ["vehicle_type", "count"]
        fig_vt = px.bar(vt, x="count", y="vehicle_type", orientation="h", color_discrete_sequence=["#F59E0B"])
        fig_vt.update_layout(
            paper_bgcolor="#0F1320", plot_bgcolor="#0F1320",
            font_color="#C9CDD9", height=320, margin=dict(l=0, r=10, t=10, b=10),
            yaxis_title="", xaxis_title="Violations",
        )
        st.plotly_chart(fig_vt, width="stretch")
    with col_b:
        st.markdown("**Violations by Hour of Day**")
        hr = violations["hour"].value_counts().sort_index().reset_index()
        hr.columns = ["hour", "count"]
        fig_hr = px.area(hr, x="hour", y="count", color_discrete_sequence=["#DC2626"])
        fig_hr.update_layout(
            paper_bgcolor="#0F1320", plot_bgcolor="#0F1320",
            font_color="#C9CDD9", height=320, margin=dict(l=0, r=10, t=10, b=10),
            xaxis_title="Hour", yaxis_title="Violations",
        )
        st.plotly_chart(fig_hr, width="stretch")

# ====================== TAB 2: PATROL PRIORITY LIST =========================
with tab2:
    st.subheader("Patrol Priority List")
    st.caption(
        "Ranked enforcement targets by Congestion Impact Score (CIS = Volume × Severity/Context Intensity). "
        "This is the actionable output: where to send patrols first."
    )

    display_cols = [
        "rank", "junction_name", "police_station", "n_violations",
        "dominant_violation", "dominant_vehicle", "CIS", "priority_tier",
    ]
    table = filtered[display_cols].sort_values("rank").reset_index(drop=True)
    table.columns = ["Rank", "Junction / Location", "Police Station", "Violations",
                       "Top Violation Type", "Top Vehicle", "CIS", "Priority"]

    def style_tier(val):
        color = TIER_COLORS.get(val, "#8B92A8")
        return f"background-color: {color}22; color: {color}; font-weight: 600;"

    st.dataframe(
        table.head(50).style.map(style_tier, subset=["Priority"]).format({"CIS": "{:.1f}"}),
        width="stretch", height=560,
    )

    st.download_button(
        "⬇ Download Full Priority List (CSV)",
        data=filtered.sort_values("rank").to_csv(index=False),
        file_name="patrol_priority_list.csv",
        mime="text/csv",
    )

# =========================== TAB 3: FORECAST =================================
with tab3:
    st.subheader("7-Day Violation Forecast")
    st.caption(
        "LightGBM model trained on lag features, rolling trends, and hotspot characteristics. "
        "Predicts which hotspots will see the highest violation volume in the upcoming week — "
        "enabling proactive patrol pre-positioning instead of reactive response."
    )

    fc = forecast.copy()
    if selected_station != "All Stations":
        fc = fc[fc["police_station"] == selected_station]
    fc = fc[fc["priority_tier"].isin(tiers)].sort_values("predicted_next_7day_violations", ascending=False)

    top_n = st.slider("Show top N hotspots", 5, 50, 15)
    fc_top = fc.head(top_n)

    fig_fc = px.bar(
        fc_top.sort_values("predicted_next_7day_violations"),
        x="predicted_next_7day_violations", y="junction_name",
        orientation="h", color="priority_tier", color_discrete_map=TIER_COLORS,
        hover_data={"police_station": True},
    )
    fig_fc.update_layout(
        paper_bgcolor="#0F1320", plot_bgcolor="#0F1320",
        font_color="#C9CDD9", height=max(400, top_n * 26),
        margin=dict(l=0, r=10, t=10, b=10),
        xaxis_title="Predicted violations (next 7 days)", yaxis_title="",
        legend=dict(font=dict(color="#C9CDD9")),
    )
    st.plotly_chart(fig_fc, width="stretch")

    st.markdown("**Forecast table**")
    fc_display = fc_top[["junction_name", "police_station", "predicted_next_7day_violations", "CIS", "priority_tier"]].copy()
    fc_display.columns = ["Junction / Location", "Police Station", "Predicted Violations (7d)", "CIS", "Priority"]
    st.dataframe(
        fc_display.style.map(style_tier, subset=["Priority"]).format(
            {"Predicted Violations (7d)": "{:.0f}", "CIS": "{:.1f}"}
        ),
        width="stretch",
    )

# ======================= TAB 4: HOTSPOT DEEP-DIVE ============================
with tab4:
    st.subheader("Hotspot Deep-Dive")

    sorted_filtered = filtered.sort_values("rank").reset_index(drop=True)
    # Many hotspots share the same junction_name/police_station label (e.g. multiple
    # "No Junction" clusters under one station), which previously caused the dropdown
    # to silently collapse them into one entry and select an arbitrary low-CIS cluster.
    # Including rank + CIS makes every entry unique and lets users find high-impact
    # hotspots directly from the label instead of guessing.
    hotspot_options = (
        "#" + sorted_filtered["rank"].astype(str) + "  "
        + sorted_filtered["junction_name"] + " — " + sorted_filtered["police_station"]
        + "  (CIS " + sorted_filtered["CIS"].round(1).astype(str) + ")"
    )
    hotspot_map = dict(zip(hotspot_options, sorted_filtered["cluster_id"]))

    if len(hotspot_map) == 0:
        st.warning("No hotspots match current filters.")
    else:
        selected_label = st.selectbox("Select a hotspot to inspect (sorted by priority rank)", list(hotspot_map.keys()))
        cid = hotspot_map[selected_label]
        h_row = hotspots[hotspots["cluster_id"] == cid].iloc[0]
        v_sub = violations[violations["cluster_id"] == cid]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("CIS Score", f"{h_row['CIS']:.1f}")
        m2.metric("Priority Tier", h_row["priority_tier"])
        m3.metric("Total Violations", f"{int(h_row['n_violations']):,}")
        m4.metric("Active Days", f"{int(h_row['days_active'])}")

        st.markdown("**Score Composition**")
        comp = pd.DataFrame({
            "Component": ["Volume", "Severity", "Vehicle Footprint", "Road Context", "Time Risk (Peak Hour)"],
            "Score": [
                h_row["volume_score"], h_row["severity_score"], h_row["footprint_score"],
                h_row["road_context_score"], h_row["time_risk_score"],
            ],
        })
        fig_comp = px.bar(comp, x="Score", y="Component", orientation="h", range_x=[0, 1],
                           color_discrete_sequence=["#3B82F6"])
        fig_comp.update_layout(
            paper_bgcolor="#0F1320", plot_bgcolor="#0F1320", font_color="#C9CDD9",
            height=260, margin=dict(l=0, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_comp, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Violation Types at this Hotspot**")
            vt = v_sub["primary_violation"].value_counts().reset_index()
            vt.columns = ["violation", "count"]
            fig1 = px.pie(vt, names="violation", values="count", hole=0.45,
                          color_discrete_sequence=px.colors.sequential.Sunsetdark)
            fig1.update_layout(paper_bgcolor="#0F1320", font_color="#C9CDD9", height=320,
                               margin=dict(l=0, r=0, t=10, b=10),
                               legend=dict(font=dict(size=10)))
            st.plotly_chart(fig1, width="stretch")
        with col2:
            st.markdown("**Time-of-Day Pattern**")
            hr = v_sub["hour"].value_counts().sort_index().reset_index()
            hr.columns = ["hour", "count"]
            fig2 = px.bar(hr, x="hour", y="count", color_discrete_sequence=["#DC2626"])
            fig2.update_layout(paper_bgcolor="#0F1320", plot_bgcolor="#0F1320",
                               font_color="#C9CDD9", height=320, margin=dict(l=0, r=10, t=10, b=10))
            st.plotly_chart(fig2, width="stretch")

        fc_row = forecast[forecast["cluster_id"] == cid]
        if len(fc_row) > 0:
            st.info(
                f"📈 **Forecast**: ~{fc_row.iloc[0]['predicted_next_7day_violations']:.0f} violations "
                f"predicted at this hotspot over the next 7 days."
            )

st.markdown("---")
st.caption("GridLock Intelligence · Flipkart Gridlock Hackathon 2.0 · Built on Bengaluru Traffic Police violation data (Jan–May 2024)")
