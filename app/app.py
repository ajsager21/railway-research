
import sys
from pathlib import Path


import streamlit as st
import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))

from src.strategies import run_strategy

DATA_PATH = PROJECT_DIR / "data" / "processed" / "rail_projects.parquet"

st.set_page_config(
    page_title="U.S. Passenger Rail Investment Simulator",
    page_icon="🚆",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    data = gpd.read_parquet(DATA_PATH)
    return data.to_crs(epsg=4326)


projects = load_data()

# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------

st.sidebar.title("Investment Scenario")

budget = st.sidebar.slider(
    "Investment budget ($ billions)",
    min_value=1.0,
    max_value=20.0,
    value=5.0,
    step=0.5
)

strategy = st.sidebar.selectbox(
    "Investment strategy",
    [
        "Population-first",
        "Ridership-first",
        "Network-aware",
        "Connectivity-first"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Explore alternative approaches to allocating "
    "federal passenger rail investment."
)

# --------------------------------------------------
# RUN INVESTMENT MODEL
# --------------------------------------------------

portfolio = run_strategy(
    budget_b=budget,
    strategy=strategy,
    projects_df=projects
)

total_cost = portfolio["total_cost_mid_b"].sum()

corridor_count = len(portfolio)

unique_metros = len(
    set(portfolio["metro_a"]) |
    set(portfolio["metro_b"])
)

ridership_index = portfolio["ridership_potential_index"].sum()

budget_used = total_cost / budget * 100 if budget > 0 else 0

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("U.S. Passenger Rail Investment Simulator")

st.markdown(
    """
    **Explore how different investment strategies could shape
    the future of passenger rail in the United States.**

    Adjust the investment budget and allocation strategy to see
    which metropolitan corridors are prioritized.
    """
)

st.divider()

# --------------------------------------------------
# KEY METRICS
# --------------------------------------------------

st.subheader("Portfolio Overview")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Selected Corridors", f"{corridor_count:,}")

col2.metric("Metropolitan Areas", f"{unique_metros:,}")

col3.metric("Estimated Investment", f"${total_cost:.2f}B")

col4.metric("Budget Utilization", f"{budget_used:.1f}%")

col5.metric("Ridership Index", f"{ridership_index:.1f}")

st.divider()

# --------------------------------------------------
# 
# --------------------------------------------------
if not portfolio.empty:

    lons = []
    lats = []
    hover_data = []

    # Combine all corridors into one map trace
    for row in portfolio.itertuples():

        coords = list(row.geometry.coords)

        for lon, lat in coords:
            lons.append(lon)
            lats.append(lat)

            hover_data.append([
                row.metro_a,
                row.metro_b,
                row.total_cost_mid_b,
                row.ridership_potential_index
            ])

        # Separate corridors so lines don't connect
        lons.append(None)
        lats.append(None)
        hover_data.append(None)

    fig = go.Figure(
        go.Scattermap(
            lon=lons,
            lat=lats,
            mode="lines",
            line=dict(width=2.5),
            customdata=hover_data,
            hovertemplate=(
                "<b>%{customdata[0]} – %{customdata[1]}</b><br>"
                "Estimated Cost: $%{customdata[2]:.2f}B<br>"
                "Ridership Index: %{customdata[3]:.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        map=dict(
            style="carto-positron",
            center=dict(lat=39.5, lon=-98.35),
            zoom=2.7
        ),
        height=650,
        margin=dict(l=0, r=0, t=0, b=0)
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.warning("No projects fit within this budget.")
# --------------------------------------------------
# INVESTMENT TABLE
# --------------------------------------------------

st.subheader("Selected Corridor Investments")

display_columns = [
    "metro_a",
    "metro_b",
    "total_cost_mid_b",
    "ridership_potential_index",
    "straight_line_miles"
]

available_columns = [
    col for col in display_columns
    if col in portfolio.columns
]

display_df = portfolio[available_columns].copy()

display_df = display_df.rename(
    columns={
        "metro_a": "Origin Metro",
        "metro_b": "Destination Metro",
        "total_cost_mid_b": "Estimated Cost ($B)",
        "ridership_potential_index": "Ridership Index",
        "straight_line_miles": "Distance (Miles)"
    }
)

st.dataframe(
    display_df.sort_values(
        "Estimated Cost ($B)",
        ascending=False
    ) if not display_df.empty else display_df,
    use_container_width=True,
    hide_index=True
)

# --------------------------------------------------
# METHODOLOGY NOTE
# --------------------------------------------------

with st.expander("About this model and its limitations"):

    st.markdown(
        """
        This simulator uses a screening-level model to compare
        alternative passenger rail investment strategies.

        **Important limitations:**

        - Corridor geometries represent conceptual metro-to-metro
          connections, not engineered rail alignments.
        - Cost estimates are modeled assumptions, not engineering
          or construction estimates.
        - The ridership potential index is a comparative proxy,
          not a forecast of actual passenger trips.
        - Metropolitan population represents the population of
          unique metro endpoints, not actual riders or people served.
        - Investment portfolios are generated using greedy
          heuristics and are not guaranteed to be globally optimal.
        """
    )
