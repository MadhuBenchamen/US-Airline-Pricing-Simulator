from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

st.set_page_config(
    page_title="U.S. Airline Route Revenue & Pricing Simulator",
    page_icon="✈️",
    layout="wide",
)

# Consistent, uncluttered color palette
NAVY = "#1B4F72"
BLUE = "#2E86C1"
TEAL = "#1E8449"
CORAL = "#C0392B"
GRAY = "#BDC3C7"
DARK_GRAY = "#5D6D7E"

DATA_PATH = Path(__file__).resolve().parent / "dot_airfare_cleaned_2022_2026.csv"

DISTANCE_ORDER = [
    "Short-Haul (<500 mi)",
    "Medium-Haul (500-1,499 mi)",
    "Long-Haul (1,500+ mi)",
]
STRUCTURE_ORDER = [
    "Competitive (<40% Share)",
    "Moderate (40%-59% Share)",
    "Dominated (>=60% Share)",
]
STRUCTURE_LABELS = {
    "Competitive (<40% Share)": "Competitive (<40% share)",
    "Moderate (40%-59% Share)": "Moderate (40%–59% share)",
    "Dominated (>=60% Share)": "One Airline Dominates (60%+ share)",
}
TIER_DISPLAY = {
    "Legacy": "Legacy (Delta, United, American, Alaska)",
    "Low-Cost": "Low-Cost (Southwest, JetBlue)",
    "Ultra-Low-Cost": "Budget (Spirit, Frontier, Allegiant, etc.)",
}
TIER_FROM_DISPLAY = {v: k for k, v in TIER_DISPLAY.items()}
QUARTER_LABELS = {
    1: "Q1: Winter (Jan–Mar)",
    2: "Q2: Spring (Apr–Jun)",
    3: "Q3: Summer (Jul–Sep)",
    4: "Q4: Holiday (Oct–Dec)",
}
QUARTER_DAYS = {1: 90, 2: 91, 3: 92, 4: 92}


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["quarterly_pax"] = df["passengers"] * df["days_in_quarter"]
    df["period_sort"] = df["year"] * 10 + df["quarter"]
    df["budget_status"] = np.where(
        df["has_ulcc_competition"],
        "With a Budget Airline",
        "Without a Budget Airline",
    )
    return df


@st.cache_resource
def build_price_model(df: pd.DataFrame):
    feature_cols = [
        "nsmiles",
        "passengers",
        "quarter",
        "large_ms",
        "has_ulcc_competition",
        "carrier_lg_tier",
    ]
    X = pd.get_dummies(
        df[feature_cols],
        columns=["quarter", "carrier_lg_tier"],
        drop_first=False,
        dtype=float,
    )
    y = df["fare"]

    # Honest unseen-route validation (matches Colab Step 4A)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups=df["route"]))
    eval_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    eval_model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    preds = eval_model.predict(X.iloc[te_idx])

    metrics = {
        "r2": float(r2_score(y.iloc[te_idx], preds)),
        "mae": float(mean_absolute_error(y.iloc[te_idx], preds)),
        "rmse": float(np.sqrt(mean_squared_error(y.iloc[te_idx], preds))),
        "within_25": float((np.abs(y.iloc[te_idx] - preds) <= 25).mean() * 100),
        "within_50": float((np.abs(y.iloc[te_idx] - preds) <= 50).mean() * 100),
    }

    imp = pd.Series(eval_model.feature_importances_, index=X.columns)
    importance_df = pd.DataFrame(
        {
            "Factor": [
                "Flight Distance (Miles)",
                "Main Airline Type (Legacy / Low-Cost / Budget)",
                "Daily Passenger Volume",
                "Main Airline Route Share (%)",
                "Budget Airline Competitor Present",
                "Season (Quarter Q1–Q4)",
            ],
            "Importance_Pct": [
                imp["nsmiles"] * 100,
                imp[[c for c in imp.index if c.startswith("carrier_lg_tier_")]].sum() * 100,
                imp["passengers"] * 100,
                imp["large_ms"] * 100,
                imp["has_ulcc_competition"] * 100,
                imp[[c for c in imp.index if c.startswith("quarter_")]].sum() * 100,
            ],
        }
    ).sort_values("Importance_Pct", ascending=True)

    # Fit production model on all 2022-2026 Q1 data for live Mode 2 estimates
    prod_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    prod_model.fit(X, y)

    return prod_model, list(X.columns), metrics, importance_df


if not DATA_PATH.exists():
    st.error(
        "Could not find `dot_airfare_cleaned_2022_2026.csv` in the same folder as `app.py`. "
        "Please upload both files to the root of your GitHub repository."
    )
    st.stop()

df = load_data(DATA_PATH)
model, model_columns, model_metrics, importance_df = build_price_model(df)

# Pre-compute actual DOT distance-band budget airline fare discounts for Tab 3 Mode 1
ulcc_band_avg = (
    df.groupby(["distance_band", "has_ulcc_competition"])["fare"].mean().unstack()
)
ulcc_discount_map = {}
for band in DISTANCE_ORDER:
    if band in ulcc_band_avg.index:
        no_u = ulcc_band_avg.loc[band, False]
        yes_u = ulcc_band_avg.loc[band, True]
        ulcc_discount_map[band] = float((no_u - yes_u) / no_u)
    else:
        ulcc_discount_map[band] = 0.12

# ==============================================================================
# SIDEBAR: ONLY 3 SIMPLE FILTERS (DASHBOARD TABS 1 & 2 ONLY)
# ==============================================================================
with st.sidebar:
    st.header("Dashboard Filters")
    st.caption(
        "Adjust these filters to explore **Tab 1** and **Tab 2**. "
        "The **Interactive Pricing Simulator (Tab 3)** always uses the full 2022–2026 dataset."
    )

    year_range = st.slider(
        "Years Included",
        min_value=int(df["year"].min()),
        max_value=int(df["year"].max()),
        value=(2022, 2026),
        step=1,
    )

    selected_distances = st.multiselect(
        "Flight Distance",
        options=DISTANCE_ORDER,
        default=DISTANCE_ORDER,
    )

    selected_tiers_disp = st.multiselect(
        "Main Airline Type",
        options=list(TIER_DISPLAY.values()),
        default=list(TIER_DISPLAY.values()),
    )
    selected_tiers = [TIER_FROM_DISPLAY[t] for t in selected_tiers_disp]

    st.divider()
    st.caption(
        "**Official Data Source:** U.S. Dept. of Transportation (DOT) Consumer Airfare Report "
        "(Table 1, 2022 Q1–2026 Q1)."
    )

filtered = df[
    (df["year"] >= year_range[0])
    & (df["year"] <= year_range[1])
    & (df["distance_band"].isin(selected_distances))
    & (df["carrier_lg_tier"].isin(selected_tiers))
].copy()

# ==============================================================================
# HEADER & 3 CLEAN HEADLINE NUMBERS
# ==============================================================================
st.title("U.S. Airline Route Revenue & Pricing Simulator")
st.caption(
    "Data-driven insights and interactive pricing tool built from official U.S. Department of Transportation airfare records (2022 Q1 – 2026 Q1)"
)

if filtered.empty:
    st.warning("No routes match your current sidebar filters. Please select at least one Flight Distance and Airline Type.")
    st.stop()

tot_rev_b = filtered["est_quarterly_revenue"].sum() / 1e9
tot_pax = filtered["quarterly_pax"].sum()
w_avg_fare = filtered["est_quarterly_revenue"].sum() / tot_pax if tot_pax > 0 else 0.0
avg_route_rev_m = filtered["est_quarterly_revenue"].mean() / 1e6

k1, k2, k3 = st.columns(3)
k1.metric(
    "Total Estimated Ticket Revenue",
    f"${tot_rev_b:,.2f}B",
    f"Across {filtered['route'].nunique():,} U.S. city pairs",
    delta_color="off",
)
k2.metric(
    "Typical One-Way Ticket Price",
    f"${w_avg_fare:,.2f}",
    "Passenger-weighted average fare",
    delta_color="off",
)
k3.metric(
    "Average Route Revenue per Quarter",
    f"${avg_route_rev_m:,.1f}M",
    f"{filtered['year_quarter'].nunique()} quarters selected",
    delta_color="off",
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. The Big Picture",
        "2. Why Ticket Prices Differ",
        "3. Interactive Pricing Simulator",
        "4. How It Works & Data Notes",
    ]
)

# ==============================================================================
# TAB 1: THE BIG PICTURE (BI DASHBOARD — PART 1)
# ==============================================================================
with tab1:
    st.subheader("Where the Money Is: Highest-Earning U.S. Flight Routes")
    top10 = (
        filtered.groupby("route", as_index=False)
        .agg(
            Avg_Qtr_Rev_M=("est_quarterly_revenue", lambda x: x.mean() / 1e6),
            Avg_Fare=("fare", "mean"),
            Avg_Daily_Pax=("passengers", "mean"),
            Avg_Miles=("nsmiles", "mean"),
            Top_Airline=("carrier_lg_name", lambda x: x.mode().iloc[0]),
        )
        .sort_values("Avg_Qtr_Rev_M", ascending=False)
        .head(10)
        .iloc[::-1]
    )

    lead_route = top10.iloc[-1]
    st.markdown(
        f"**Key Takeaway:** **{lead_route['route']}** leads the selected market, averaging "
        f"**\\${lead_route['Avg_Qtr_Rev_M']:,.1f}M per quarter** "
        f"({lead_route['Avg_Daily_Pax']:,.0f} daily flyers at \\${lead_route['Avg_Fare']:,.0f} average one-way fare)."
    )

    fig_top = go.Figure(
        go.Bar(
            x=top10["Avg_Qtr_Rev_M"],
            y=top10["route"],
            orientation="h",
            marker_color=[NAVY if i == len(top10) - 1 else BLUE for i in range(len(top10))],
            text=[f"${v:,.1f}M" for v in top10["Avg_Qtr_Rev_M"]],
            textposition="outside",
            customdata=np.stack(
                (top10["Avg_Daily_Pax"], top10["Avg_Fare"], top10["Top_Airline"]),
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Avg Quarterly Revenue: $%{x:,.1f}M<br>"
                "Avg Daily Flyers: %{customdata[0]:,.0f}<br>"
                "Avg One-Way Ticket: $%{customdata[1]:,.2f}<br>"
                "Largest Airline: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig_top.update_layout(
        xaxis_title="Average Quarterly Route Revenue (Millions USD)",
        yaxis_title="",
        xaxis=dict(tickprefix="$", ticksuffix="M", range=[0, top10["Avg_Qtr_Rev_M"].max() * 1.18]),
        height=440,
        margin=dict(l=10, r=20, t=20, b=40),
    )
    st.plotly_chart(fig_top, use_container_width=True)

    st.divider()
    st.subheader("Revenue Over Time & Best Seasons")
    view_choice = st.radio(
        "Choose a view:",
        ["Quarterly Trend (2022–2026 Q1)", "Best Seasons of the Year (Q1–Q4)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view_choice == "Quarterly Trend (2022–2026 Q1)":
        q_trend = (
            filtered.groupby(["period_sort", "year_quarter"], as_index=False)
            .agg(
                Total_Rev_B=("est_quarterly_revenue", lambda x: x.sum() / 1e9),
                Avg_Fare=("fare", "mean"),
            )
            .sort_values("period_sort")
        )
        st.markdown(
            f"**Key Takeaway:** Quarterly revenue peaked in mid-2024, while average ticket prices climbed steadily to "
            f"**\\${q_trend['Avg_Fare'].iloc[-1]:,.2f}** in **{q_trend['year_quarter'].iloc[-1]}**."
        )

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Bar(
                x=q_trend["year_quarter"],
                y=q_trend["Total_Rev_B"],
                name="Total Revenue ($B)",
                marker_color=BLUE,
                opacity=0.82,
                hovertemplate="<b>%{x}</b><br>Total Revenue: $%{y:,.2f}B<extra></extra>",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=q_trend["year_quarter"],
                y=q_trend["Avg_Fare"],
                name="Average Ticket Price ($)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=CORAL, width=3),
                marker=dict(size=7),
                hovertemplate="<b>%{x}</b><br>Avg Ticket Price: $%{y:,.2f}<extra></extra>",
            )
        )
        fig_trend.update_layout(
            xaxis_title="Quarter",
            yaxis=dict(title="Total Quarterly Revenue ($ Billions)", tickprefix="$", ticksuffix="B"),
            yaxis2=dict(
                title="Average One-Way Ticket ($)",
                overlaying="y",
                side="right",
                tickprefix="$",
                range=[0, max(q_trend["Avg_Fare"].max() * 1.25, 300)],
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=410,
            margin=dict(l=10, r=10, t=30, b=40),
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        st.caption("Note: 2026 includes Q1 only (the latest federal quarter published by the DOT).")
    else:
        full_yrs = filtered[filtered["year"] <= 2025]
        seas_source = full_yrs if not full_yrs.empty else filtered
        n_years = max(seas_source["year"].nunique(), 1)
        seas = (
            seas_source.groupby("quarter", as_index=False)
            .agg(
                Avg_Qtr_Rev_B=("est_quarterly_revenue", lambda x: x.sum() / n_years / 1e9),
                Avg_Fare=("fare", "mean"),
                Avg_Daily_Pax=("passengers", "mean"),
            )
            .sort_values("quarter")
        )
        seas["Season"] = seas["quarter"].map(QUARTER_LABELS)
        best_s = seas.loc[seas["Avg_Qtr_Rev_B"].idxmax()]
        slow_s = seas.loc[seas["Avg_Qtr_Rev_B"].idxmin()]

        st.markdown(
            f"**Key Takeaway:** **{best_s['Season']}** brings in the most ticket revenue "
            f"(**\\${best_s['Avg_Qtr_Rev_B']:,.2f}B** on average), while **{slow_s['Season']}** is the slowest "
            f"(**\\${slow_s['Avg_Qtr_Rev_B']:,.2f}B**). Surprisingly, Summer (Q3) has the lowest average ticket price as leisure travel surges."
        )

        bar_colors = [
            NAVY if q == best_s["quarter"] else (GRAY if q == slow_s["quarter"] else BLUE)
            for q in seas["quarter"]
        ]
        fig_seas = go.Figure(
            go.Bar(
                x=seas["Season"],
                y=seas["Avg_Qtr_Rev_B"],
                marker_color=bar_colors,
                text=[
                    f"${rev:,.2f}B<br>(Avg ${fare:,.0f})"
                    for rev, fare in zip(seas["Avg_Qtr_Rev_B"], seas["Avg_Fare"])
                ],
                textposition="outside",
                customdata=np.stack((seas["Avg_Fare"], seas["Avg_Daily_Pax"]), axis=-1),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Avg Quarterly Revenue: $%{y:,.2f}B<br>"
                    "Avg One-Way Ticket: $%{customdata[0]:,.2f}<br>"
                    "Avg Daily Flyers per Route: %{customdata[1]:,.0f}<extra></extra>"
                ),
            )
        )
        fig_seas.update_layout(
            xaxis_title="",
            yaxis_title="Average Total Revenue per Quarter ($ Billions)",
            yaxis=dict(tickprefix="$", ticksuffix="B", range=[0, seas["Avg_Qtr_Rev_B"].max() * 1.25]),
            height=410,
            margin=dict(l=10, r=10, t=20, b=40),
        )
        st.plotly_chart(fig_seas, use_container_width=True)
        if not full_yrs.empty:
            st.caption("Calculated using full calendar years (2022–2025) so partial-year 2026 Q1 does not distort Q1 totals.")

# ==============================================================================
# TAB 2: WHY TICKET PRICES DIFFER (BI DASHBOARD — PART 2)
# ==============================================================================
with tab2:
    st.subheader("The Budget Airline Effect: How Much Cheaper Are Routes With Competition?")

    ulcc_grp = (
        filtered.groupby(["distance_band", "budget_status"], as_index=False)
        .agg(
            Avg_Fare=("fare", "mean"),
            Avg_Spread=("fare_spread", "mean"),
            Routes=("route", "count"),
        )
    )
    ulcc_grp["distance_band"] = pd.Categorical(
        ulcc_grp["distance_band"], categories=DISTANCE_ORDER, ordered=True
    )
    ulcc_grp = ulcc_grp.sort_values(["distance_band", "budget_status"])

    piv_u = ulcc_grp.pivot(index="distance_band", columns="budget_status", values="Avg_Fare")
    if (
        "Without a Budget Airline" in piv_u.columns
        and "With a Budget Airline" in piv_u.columns
        and not piv_u.dropna().empty
    ):
        diffs = (piv_u["Without a Budget Airline"] - piv_u["With a Budget Airline"]).dropna()
        pcts = (diffs / piv_u.loc[diffs.index, "Without a Budget Airline"] * 100).dropna()
        max_band = diffs.idxmax()
        st.markdown(
            f"**Key Takeaway:** When a budget airline (Spirit, Frontier, Allegiant, etc.) holds at least 10% of a route, "
            f"average ticket prices drop across every flight distance—saving flyers up to **\\${diffs[max_band]:,.0f} per one-way ticket "
            f"({pcts[max_band]:.1f}%)** on **{max_band}** flights."
        )
    else:
        st.markdown(
            "**Key Takeaway:** Budget airline presence consistently lowers average ticket prices across comparable flight distances."
        )

    fig_ulcc = px.bar(
        ulcc_grp,
        x="distance_band",
        y="Avg_Fare",
        color="budget_status",
        barmode="group",
        category_orders={
            "distance_band": DISTANCE_ORDER,
            "budget_status": ["Without a Budget Airline", "With a Budget Airline"],
        },
        color_discrete_map={
            "Without a Budget Airline": CORAL,
            "With a Budget Airline": TEAL,
        },
        text=ulcc_grp["Avg_Fare"].map(lambda x: f"${x:,.0f}"),
        custom_data=["Avg_Spread", "Routes"],
    )
    fig_ulcc.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b> — %{fullData.name}<br>"
            "Avg One-Way Ticket: $%{y:,.2f}<br>"
            "Avg Price Gap (Largest vs. Cheapest): $%{customdata[0]:,.2f}<br>"
            "Route-Quarters Analyzed: %{customdata[1]:,}<extra></extra>"
        ),
    )
    fig_ulcc.update_layout(
        xaxis_title="",
        yaxis_title="Average One-Way Ticket Price ($)",
        yaxis=dict(tickprefix="$", range=[0, ulcc_grp["Avg_Fare"].max() * 1.2]),
        legend_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=410,
        margin=dict(l=10, r=10, t=30, b=40),
    )
    st.plotly_chart(fig_ulcc, use_container_width=True)

    st.divider()
    st.subheader("Does Controlling a Route Let Airlines Charge More?")

    ms_grp = (
        filtered.groupby("market_structure", as_index=False)
        .agg(
            Avg_Yield=("yield_per_mile", "mean"),
            Avg_Fare=("fare", "mean"),
            Avg_Miles=("nsmiles", "mean"),
            Routes=("route", "count"),
        )
    )
    ms_grp["market_structure"] = pd.Categorical(
        ms_grp["market_structure"], categories=STRUCTURE_ORDER, ordered=True
    )
    ms_grp = ms_grp.sort_values("market_structure")
    ms_grp["Label"] = ms_grp["market_structure"].map(STRUCTURE_LABELS)

    comp_row = ms_grp[ms_grp["market_structure"] == "Competitive (<40% Share)"]
    dom_row = ms_grp[ms_grp["market_structure"] == "Dominated (>=60% Share)"]
    if not comp_row.empty and not dom_row.empty:
        y_comp = comp_row["Avg_Yield"].iloc[0]
        y_dom = dom_row["Avg_Yield"].iloc[0]
        prem_pct = (y_dom - y_comp) / y_comp * 100
        st.markdown(
            f"**Key Takeaway:** Yes—when one airline controls **60% or more** of a route, passengers pay "
            f"**\\${y_dom:.2f} per mile flown** compared to **\\${y_comp:.2f} per mile** on competitive routes "
            f"(**+{prem_pct:.1f}% more per mile**). Raw ticket prices look similar only because dominated routes are shorter on average "
            f"({dom_row['Avg_Miles'].iloc[0]:,.0f} mi vs. {comp_row['Avg_Miles'].iloc[0]:,.0f} mi)."
        )

    fig_ms = go.Figure(
        go.Bar(
            x=ms_grp["Label"],
            y=ms_grp["Avg_Yield"],
            marker_color=[
                TEAL if s == "Competitive (<40% Share)" else (BLUE if s == "Moderate (40%-59% Share)" else CORAL)
                for s in ms_grp["market_structure"]
            ],
            text=[f"${v:.2f} / mile" for v in ms_grp["Avg_Yield"]],
            textposition="outside",
            width=0.5,
            customdata=np.stack((ms_grp["Avg_Fare"], ms_grp["Avg_Miles"], ms_grp["Routes"]), axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Price per Mile Flown: $%{y:.2f}<br>"
                "Avg One-Way Ticket: $%{customdata[0]:,.2f}<br>"
                "Avg Flight Distance: %{customdata[1]:,.0f} miles<br>"
                "Route-Quarters: %{customdata[2]:,}<extra></extra>"
            ),
        )
    )
    fig_ms.update_layout(
        xaxis_title="",
        yaxis_title="Average Price per Mile Flown ($)",
        yaxis=dict(tickprefix="$", range=[0, ms_grp["Avg_Yield"].max() * 1.25]),
        height=390,
        margin=dict(l=10, r=10, t=20, b=40),
    )
    st.plotly_chart(fig_ms, use_container_width=True)

    # Two clean, closed-by-default "Explore Further" boxes so page stays uncluttered
    with st.expander("🔍 Look Up Any U.S. Route (1,266 City Pairs)"):
        all_routes = sorted(df["route"].unique())
        default_idx = all_routes.index("Miami, FL - New York City, NY") if "Miami, FL - New York City, NY" in all_routes else 0
        chosen_route = st.selectbox("Type or pick a city pair:", all_routes, index=default_idx, key="lookup_route")
        r_hist = df[df["route"] == chosen_route].sort_values("period_sort")

        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("Flight Distance", f"{r_hist['nsmiles'].iloc[-1]:,} miles")
        rc2.metric("Latest Avg Ticket", f"${r_hist['fare'].iloc[-1]:,.2f}", r_hist["year_quarter"].iloc[-1], delta_color="off")
        rc3.metric("Largest Airline (Latest)", r_hist["carrier_lg_name"].iloc[-1], f"{r_hist['large_ms'].iloc[-1]*100:.0f}% route share", delta_color="off")

        fig_r = go.Figure()
        fig_r.add_trace(
            go.Scatter(
                x=r_hist["year_quarter"],
                y=r_hist["fare"],
                name="Overall Avg Ticket ($)",
                mode="lines+markers",
                line=dict(color=NAVY, width=3),
            )
        )
        fig_r.add_trace(
            go.Scatter(
                x=r_hist["year_quarter"],
                y=r_hist["fare_low"],
                name="Lowest-Fare Carrier ($)",
                mode="lines+markers",
                line=dict(color=TEAL, width=2, dash="dash"),
            )
        )
        fig_r.update_layout(
            title=f"Historical Ticket Prices: {chosen_route}",
            xaxis_title="Quarter",
            yaxis_title="One-Way Ticket Price ($)",
            yaxis=dict(tickprefix="$"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=340,
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with st.expander("✈️ Compare the Major Airlines"):
        car_tbl = (
            filtered.groupby(["carrier_lg_name", "carrier_lg_tier"], as_index=False)
            .agg(
                Routes_Led=("route", "count"),
                Total_Corridor_Rev_B=("est_quarterly_revenue", lambda x: x.sum() / 1e9),
                Avg_Route_Share_Pct=("large_ms", lambda x: x.mean() * 100),
                Avg_Ticket=("fare_lg", "mean"),
                Avg_Price_Gap=("fare_spread", "mean"),
            )
            .sort_values("Routes_Led", ascending=False)
            .head(8)
        )
        car_tbl["carrier_lg_tier"] = car_tbl["carrier_lg_tier"].replace({"Ultra-Low-Cost": "Budget"})
        car_tbl = car_tbl.rename(
            columns={
                "carrier_lg_name": "Airline",
                "carrier_lg_tier": "Type",
                "Routes_Led": "Route-Quarters Led",
                "Total_Corridor_Rev_B": "Corridor Revenue ($B)",
                "Avg_Route_Share_Pct": "Avg Share (%)",
                "Avg_Ticket": "Avg Ticket ($)",
                "Avg_Price_Gap": "Price Gap vs. Cheapest ($)",
            }
        )
        st.dataframe(
            car_tbl.style.format(
                {
                    "Route-Quarters Led": "{:,}",
                    "Corridor Revenue ($B)": "${:,.2f}B",
                    "Avg Share (%)": "{:.1f}%",
                    "Avg Ticket ($)": "${:,.2f}",
                    "Price Gap vs. Cheapest ($)": "${:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ==============================================================================
# TAB 3: INTERACTIVE PRICING SIMULATOR (FUNCTIONAL BUSINESS PILOT)
# ==============================================================================
with tab3:
    st.subheader("Interactive Airline Pricing & Revenue Simulator")
    st.caption(
        "Hands-on decision tool: test ticket pricing strategies on real U.S. routes or estimate a fair price for a brand-new route."
    )

    pilot_mode = st.radio(
        "Select Simulator Tool:",
        [
            "Mode 1: Test a Price on an Existing Route",
            "Mode 2: Estimate a Fair Price for a New Route (AI Model)",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    # --------------------------------------------------------------------------
    # MODE 1: EXISTING ROUTE PRICING & BUDGET AIRLINE SHOCK SIMULATOR
    # --------------------------------------------------------------------------
    if pilot_mode == "Mode 1: Test a Price on an Existing Route":
        left, right = st.columns([1, 1.45], gap="large")

        with left:
            st.markdown("#### 1. Set Up Your Route Scenario")
            route_list = sorted(df["route"].unique())
            default_r = (
                route_list.index("Los Angeles, CA - New York City, NY")
                if "Los Angeles, CA - New York City, NY" in route_list
                else 0
            )
            sim_route = st.selectbox("Pick a Real U.S. Route:", route_list, index=default_r)

            season_label = st.selectbox(
                "Target Season:",
                options=list(QUARTER_LABELS.values()),
                index=1,
            )
            sim_q = [k for k, v in QUARTER_LABELS.items() if v == season_label][0]

            route_all = df[df["route"] == sim_route].sort_values("period_sort")
            route_q = route_all[route_all["quarter"] == sim_q]
            if not route_q.empty:
                base_fare = float(route_q["fare"].mean())
                base_pax = float(route_q["passengers"].mean())
                season_note = f"Based on {len(route_q)} historical {season_label.split(':')[0]} quarters for this route."
            else:
                base_fare = float(route_all["fare"].mean())
                base_pax = float(route_all["passengers"].mean())
                season_note = (
                    f"This route did not appear in the DOT Top 1,000 in {season_label.split(':')[0]}; "
                    f"using its overall historical average ({len(route_all)} quarters)."
                )

            latest_row = route_all.iloc[-1]
            route_band = latest_row["distance_band"]
            currently_has_ulcc = bool(latest_row["has_ulcc_competition"])
            band_ulcc_discount = ulcc_discount_map.get(route_band, 0.12)

            st.caption(
                f"{season_note} **Distance:** {int(latest_row['nsmiles']):,} mi | "
                f"**Largest Airline:** {latest_row['carrier_lg_name']} ({latest_row['large_ms']*100:.0f}% share)"
            )

            min_p = max(50, int(round(base_fare * 0.55 / 5) * 5))
            max_p = max(min_p + 100, int(round(base_fare * 1.55 / 5) * 5))
            default_p = int(round(base_fare / 5) * 5)
            default_p = min(max(default_p, min_p), max_p)

            proposed_fare = st.slider(
                "Proposed One-Way Ticket Price ($):",
                min_value=min_p,
                max_value=max_p,
                value=default_p,
                step=5,
                format="$%d",
            )

            traveler_profiles = {
                "Mostly Business Travelers (less price-sensitive)": -0.75,
                "Mixed Business & Leisure (balanced)": -1.00,
                "Mostly Vacationers (very price-sensitive)": -1.25,
            }
            profile_label = st.selectbox(
                "Who Flies This Route?",
                options=list(traveler_profiles.keys()),
                index=1,
            )
            elasticity = traveler_profiles[profile_label]

            if not currently_has_ulcc:
                shock_active = st.checkbox(
                    f"Simulate a Budget Airline Entering This Route (-{band_ulcc_discount*100:.1f}% price pressure)",
                    value=False,
                )
                shock_type = "entry" if shock_active else "none"
            else:
                st.caption("ℹ️ A budget airline already operates on this route in recent DOT records.")
                shock_active = st.checkbox(
                    f"Simulate the Budget Airline Leaving This Route (+{band_ulcc_discount*100:.1f}% pricing room)",
                    value=False,
                )
                shock_type = "exit" if shock_active else "none"

        # Linear demand curve calibrated to traveler sensitivity around the competitive reference price
        days_q = QUARTER_DAYS[sim_q]
        base_rev = base_pax * base_fare * days_q

        if shock_type == "entry":
            ref_fare = base_fare * (1.0 - band_ulcc_discount)
        elif shock_type == "exit":
            ref_fare = base_fare * (1.0 + band_ulcc_discount)
        else:
            ref_fare = base_fare

        def sim_demand(price: float) -> float:
            q_est = base_pax * (1.0 + elasticity * ((price - ref_fare) / ref_fare))
            return float(np.clip(q_est, 0.0, base_pax * 1.60))

        def sim_revenue(price: float) -> float:
            return sim_demand(price) * price * days_q

        proj_pax = sim_demand(proposed_fare)
        proj_rev = sim_revenue(proposed_fare)
        rev_delta = proj_rev - base_rev
        rev_delta_pct = (rev_delta / base_rev * 100) if base_rev > 0 else 0.0

        price_grid = np.linspace(min_p, max_p, 120)
        rev_grid = np.array([sim_revenue(p) for p in price_grid])
        opt_idx = int(np.argmax(rev_grid))
        opt_fare = float(price_grid[opt_idx])
        opt_rev = float(rev_grid[opt_idx])

        with right:
            st.markdown("#### 2. Projected Financial Impact")
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Estimated Daily Flyers",
                f"{proj_pax:,.0f}",
                f"{proj_pax - base_pax:+,.0f} vs. baseline",
            )
            m2.metric(
                "Projected Quarterly Revenue",
                f"${proj_rev / 1e6:,.2f}M",
                f"{rev_delta_pct:+.1f}% vs. baseline",
            )
            m3.metric(
                "Dollar Impact per Quarter",
                f"${rev_delta / 1e6:+,.2f}M",
                f"Baseline: ${base_rev / 1e6:,.2f}M",
                delta_color="off",
            )

            # Revenue Optimization Curve
            fig_curve = go.Figure()
            fig_curve.add_trace(
                go.Scatter(
                    x=price_grid,
                    y=rev_grid / 1e6,
                    mode="lines",
                    name="Projected Revenue Curve",
                    line=dict(color=BLUE, width=3),
                    hovertemplate="Ticket Price: $%{x:,.0f}<br>Quarterly Revenue: $%{y:,.2f}M<extra></extra>",
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[base_fare],
                    y=[base_rev / 1e6],
                    mode="markers",
                    name=f"Historical Baseline (${base_fare:,.0f})",
                    marker=dict(color=DARK_GRAY, size=11, symbol="diamond"),
                    hovertemplate="Historical Baseline<br>Price: $%{x:,.0f}<br>Revenue: $%{y:,.2f}M<extra></extra>",
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[opt_fare],
                    y=[opt_rev / 1e6],
                    mode="markers",
                    name=f"Highest-Revenue Sweet Spot (${opt_fare:,.0f})",
                    marker=dict(color=TEAL, size=12, symbol="star"),
                    hovertemplate="Revenue Sweet Spot<br>Price: $%{x:,.0f}<br>Revenue: $%{y:,.2f}M<extra></extra>",
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[proposed_fare],
                    y=[proj_rev / 1e6],
                    mode="markers",
                    name=f"Your Tested Price (${proposed_fare:,.0f})",
                    marker=dict(color=CORAL, size=13),
                    hovertemplate="Your Tested Price<br>Price: $%{x:,.0f}<br>Revenue: $%{y:,.2f}M<extra></extra>",
                )
            )
            fig_curve.update_layout(
                title=f"Quarterly Revenue Curve: {sim_route} ({season_label.split(':')[0]})",
                xaxis_title="One-Way Ticket Price ($)",
                yaxis_title="Projected Quarterly Revenue ($ Millions)",
                xaxis=dict(tickprefix="$"),
                yaxis=dict(tickprefix="$", ticksuffix="M"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
                height=380,
                margin=dict(l=10, r=10, t=40, b=70),
            )
            st.plotly_chart(fig_curve, use_container_width=True)

            # Plain-English Pricing Recommendation Box
            gap_to_opt = opt_fare - proposed_fare
            if shock_type == "entry" and proposed_fare > opt_fare + 10:
                st.warning(
                    f"**Recommended Action: Defend Market Share (Lower Price Toward \\${opt_fare:,.0f})** — "
                    f"If a budget airline enters this {route_band.lower()} corridor, holding fares at \\${proposed_fare:,.0f} "
                    f"risks losing flyers to the lower-cost rival. Adjusting toward **\\${opt_fare:,.0f}** protects up to "
                    f"**\\${(opt_rev - proj_rev)/1e6:,.2f}M** in quarterly revenue."
                )
            elif abs(gap_to_opt) <= 10:
                st.success(
                    f"**Recommended Action: Hold Near Your Tested Price (\\${proposed_fare:,.0f})** — "
                    f"Your proposed ticket price is right at the estimated revenue sweet spot (**\\${opt_fare:,.0f}**), "
                    f"balancing strong ticket yield without driving away flyers."
                )
            elif gap_to_opt > 10:
                st.info(
                    f"**Recommended Action: Room to Raise Price (Target \\${opt_fare:,.0f})** — "
                    f"At \\${proposed_fare:,.0f}, the airline is likely underpricing this traveler segment. Moving toward "
                    f"**\\${opt_fare:,.0f}** could add roughly **\\${(opt_rev - proj_rev)/1e6:,.2f}M** in quarterly revenue."
                )
            else:
                st.warning(
                    f"**Recommended Action: Price Is Too High (Lower Toward \\${opt_fare:,.0f})** — "
                    f"Charging \\${proposed_fare:,.0f} pushes away too many price-sensitive flyers. Reducing the fare toward "
                    f"**\\${opt_fare:,.0f}** could recover roughly **\\${(opt_rev - proj_rev)/1e6:,.2f}M** per quarter."
                )

            with st.expander("How is this estimate calculated?"):
                st.markdown(
                    r"""
                    - **Baseline:** Starts from the route's real U.S. DOT average daily passengers and average one-way fare for the chosen season.
                    - **Quarterly Revenue Formula:** `Daily Flyers × Ticket Price × Days in Quarter` (90 for Q1, 91 for Q2, 92 for Q3/Q4).
                    - **Traveler Sensitivity:** Uses a standard linear demand response calibrated to traveler type (Business `-0.75`, Mixed `-1.00`, Vacationers `-1.25`), capped at 160% of historical seat volume to reflect aircraft capacity limits.
                    - **Budget Airline Stress Test:** Shifts the competitive price benchmark using the real DOT average price gap for that flight distance band (`-8.3%` Short-Haul, `-15.9%` Medium-Haul, `-10.1%` Long-Haul).
                    """
                )

    # --------------------------------------------------------------------------
    # MODE 2: NEW ROUTE FAIR PRICE ESTIMATOR (RANDOM FOREST AI MODEL)
    # --------------------------------------------------------------------------
    else:
        left, right = st.columns([1, 1.45], gap="large")

        with left:
            st.markdown("#### 1. Describe the New Route")
            in_miles = st.slider(
                "Flight Distance (Miles):",
                min_value=150,
                max_value=2700,
                value=1200,
                step=50,
            )
            in_pax = st.slider(
                "Expected Daily Flyers (One-Way):",
                min_value=200,
                max_value=15000,
                value=1000,
                step=100,
            )
            in_season_lbl = st.selectbox(
                "Target Season:",
                options=list(QUARTER_LABELS.values()),
                index=1,
                key="new_route_q",
            )
            in_q = [k for k, v in QUARTER_LABELS.items() if v == in_season_lbl][0]

            in_tier_disp = st.selectbox(
                "Your Airline Type:",
                options=list(TIER_DISPLAY.values()),
                index=0,
            )
            in_tier = TIER_FROM_DISPLAY[in_tier_disp]

            in_share_pct = st.slider(
                "Expected Share of Route You Control (%):",
                min_value=25,
                max_value=95,
                value=55,
                step=5,
                format="%d%%",
            )

            if in_tier == "Ultra-Low-Cost":
                in_ulcc = True
                st.checkbox(
                    "Budget Airline Competitor Present?",
                    value=True,
                    disabled=True,
                    help="Automatically checked because your airline is a Budget carrier.",
                )
            else:
                in_ulcc = st.checkbox(
                    "Budget Airline Competitor Present (≥10% share)?",
                    value=False,
                )

        # Build exact feature row aligned with model_columns
        row_dict = {c: 0.0 for c in model_columns}
        row_dict["nsmiles"] = float(in_miles)
        row_dict["passengers"] = float(in_pax)
        row_dict["large_ms"] = float(in_share_pct / 100.0)
        row_dict["has_ulcc_competition"] = 1.0 if in_ulcc else 0.0
        q_col = f"quarter_{in_q}"
        if q_col in row_dict:
            row_dict[q_col] = 1.0
        t_col = f"carrier_lg_tier_{in_tier}"
        if t_col in row_dict:
            row_dict[t_col] = 1.0

        input_df = pd.DataFrame([row_dict])[model_columns]
        pred_fare = float(model.predict(input_df)[0])
        pred_rev_m = (in_pax * pred_fare * QUARTER_DAYS[in_q]) / 1e6
        pred_yield = pred_fare / in_miles
        mae_val = model_metrics["mae"]

        with right:
            st.markdown("#### 2. AI Fair-Price Estimate & Reality Check")
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Predicted Fair Ticket Price",
                f"${pred_fare:,.2f}",
                f"Typical range: ±${mae_val:,.0f}",
                delta_color="off",
            )
            c2.metric(
                "Estimated Quarterly Revenue",
                f"${pred_rev_m:,.2f}M",
                f"{QUARTER_DAYS[in_q]} days in {in_season_lbl.split(':')[0]}",
                delta_color="off",
            )
            c3.metric(
                "Price per Mile Flown",
                f"${pred_yield:.2f} / mi",
                f"{in_miles:,} miles",
                delta_color="off",
            )

            low_band = max(50.0, pred_fare - mae_val)
            high_band = pred_fare + mae_val
            st.info(
                f"**Plain-English Summary:** Based on 17,004 real U.S. DOT route records, a **{in_miles:,}-mile** "
                f"{in_tier.replace('Ultra-Low-Cost', 'Budget')} route with **{in_pax:,} daily flyers** typically supports "
                f"an average one-way fare around **\\${pred_fare:,.0f}** (realistic range: **\\${low_band:,.0f} – \\${high_band:,.0f}**)."
            )

            # Find 5 Most Similar Real DOT Routes for instant audience credibility
            latest_routes = (
                df.sort_values("period_sort")
                .groupby("route", as_index=False)
                .last()
                .copy()
            )
            dist_score = (latest_routes["nsmiles"] - in_miles).abs() / 500.0
            pax_score = (latest_routes["passengers"] - in_pax).abs() / max(in_pax, 500.0)
            tier_pen = np.where(latest_routes["carrier_lg_tier"] == in_tier, 0.0, 0.75)
            ulcc_pen = np.where(latest_routes["has_ulcc_competition"] == in_ulcc, 0.0, 0.50)
            latest_routes["similarity_dist"] = dist_score + pax_score + tier_pen + ulcc_pen

            comp_routes = (
                latest_routes.nsmallest(5, "similarity_dist")[
                    ["route", "nsmiles", "passengers", "carrier_lg_name", "fare", "est_quarterly_revenue"]
                ]
                .rename(
                    columns={
                        "route": "Real U.S. Route",
                        "nsmiles": "Miles",
                        "passengers": "Daily Flyers",
                        "carrier_lg_name": "Largest Airline",
                        "fare": "Actual Avg Ticket",
                        "est_quarterly_revenue": "Quarterly Revenue",
                    }
                )
            )
            comp_routes["Quarterly Revenue"] = comp_routes["Quarterly Revenue"] / 1e6

            st.markdown("##### Reality Check: 5 Most Similar Real U.S. Routes (Latest DOT Data)")
            st.dataframe(
                comp_routes.style.format(
                    {
                        "Miles": "{:,}",
                        "Daily Flyers": "{:,}",
                        "Actual Avg Ticket": "${:,.2f}",
                        "Quarterly Revenue": "${:,.1f}M",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

# ==============================================================================
# TAB 4: HOW IT WORKS & DATA NOTES (TRANSPARENCY & MODEL ACCURACY)
# ==============================================================================
with tab4:
    st.subheader("Data Source, Cleaning & AI Model Accuracy")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("#### Official Government Data & Preparation")
        st.markdown(
            r"""
            - **Source:** U.S. Department of Transportation (DOT) — *Consumer Airfare Report: Table 1 (Top 1,000 Contiguous State City-Pair Markets)*.
            - **Scope Used:** **17,004** verified route-quarter records spanning **2022 Q1 through 2026 Q1** (1,266 unique city pairs across 139 U.S. cities).
            - **Why Pre-2022 Rows Were Excluded:** Removed 104,031 legacy records (1996–2021) containing defunct airlines, unadjusted older fares, and pandemic travel anomalies so pricing estimates reflect today's market.
            - **Cleaning Performed:** Stripped currency/comma formatting from numeric fields, dropped 10 broken/blank portal geocoding columns and `table_1_flag`, verified **0 missing values** and **0 duplicates**, and engineered objective revenue (`Daily Flyers × Avg Fare × Days in Quarter`) and price-per-mile metrics.
            """
        )

    with col_b:
        st.markdown("#### AI Price Estimator Accuracy (Unseen Routes Test)")
        ac1, ac2, ac3 = st.columns(3)
        ac1.metric("Typical Prediction Error", f"±${model_metrics['mae']:.2f}", "Mean Absolute Error", delta_color="off")
        ac2.metric("Within $50 of Actual", f"{model_metrics['within_50']:.1f}%", "On brand-new routes", delta_color="off")
        ac3.metric("Explained Variance (R²)", f"{model_metrics['r2']:.3f}", f"RMSE: ${model_metrics['rmse']:.2f}", delta_color="off")

        st.markdown(
            r"""
            **Honest Limitations:** Because the model uses public route-level averages (not seat class, bag fees, or airport gate limits), it tends to underestimate fares on **luxury winter ski markets** (like *Eagle, CO – Miami*) and **hub-to-hub fortress routes** (like *Atlanta – Salt Lake City* on Delta).
            """
        )

    st.divider()
    st.markdown("#### What Drives U.S. Ticket Prices Most? (AI Model Feature Importance)")
    fig_imp = go.Figure(
        go.Bar(
            x=importance_df["Importance_Pct"],
            y=importance_df["Factor"],
            orientation="h",
            marker_color=[NAVY if i == len(importance_df) - 1 else BLUE for i in range(len(importance_df))],
            text=[f"{v:.1f}%" for v in importance_df["Importance_Pct"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Share of Pricing Power: %{x:.1f}%<extra></extra>",
        )
    )
    fig_imp.update_layout(
        xaxis_title="Relative Importance in Predicting Ticket Price (%)",
        yaxis_title="",
        xaxis=dict(ticksuffix="%", range=[0, importance_df["Importance_Pct"].max() * 1.18]),
        height=310,
        margin=dict(l=10, r=20, t=10, b=40),
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("Preview Cleaned DOT Dataset (First 25 Rows)"):
        preview_cols = [
            "year_quarter",
            "route",
            "nsmiles",
            "passengers",
            "fare",
            "est_quarterly_revenue",
            "yield_per_mile",
            "carrier_lg_name",
            "large_ms",
            "carrier_low_name",
            "fare_low",
            "has_ulcc_competition",
        ]
        st.dataframe(df[preview_cols].head(25), use_container_width=True, hide_index=True)
