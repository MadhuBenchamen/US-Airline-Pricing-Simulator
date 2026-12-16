# U.S. Airline Route Revenue & Pricing Simulator

Interactive Business Intelligence dashboard and functional airline pricing pilot built with **Python, Streamlit, Plotly, and scikit-learn**, powered by official **U.S. Department of Transportation (DOT)** airfare records (`2022 Q1 – 2026 Q1`).

## What This App Does
1. **The Big Picture (BI Dashboard):** Explores $368.42B in estimated domestic ticket revenue across 1,266 U.S. city pairs, highlighting top revenue corridors and seasonal revenue swings.
2. **Why Ticket Prices Differ (BI Dashboard):** Quantifies how budget airlines (Spirit, Frontier, Allegiant, etc.) lower average fares across every distance band and how route dominance raises price per mile flown (+43.5%).
3. **Interactive Pricing Simulator (Functional Pilot):**
   - **Mode 1 — Existing Route Pricing & Budget Competition Stress Test:** Test proposed one-way fares, traveler sensitivity profiles, and budget airline entry/exit scenarios on any of the 1,266 DOT routes.
   - **Mode 2 — New Route Fair Price Estimator (AI Model):** Predict fair one-way ticket prices and quarterly revenue for a new route using a Random Forest Regressor (`R² = 0.690`, `MAE = $25.97` on unseen routes), paired with a 5-route real DOT reality check.
4. **How It Works & Data Notes:** Transparent data cleaning log, model validation metrics, feature importance, and limitations.

## Repository Files
- `app.py` — Streamlit BI dashboard and interactive pricing simulator
- `dot_airfare_cleaned_2022_2026.csv` — Cleaned U.S. DOT Table 1 airfare dataset (17,004 rows, 2022 Q1–2026 Q1)
- `requirements.txt` — Python dependencies for Streamlit Community Cloud

## Data Source
U.S. Department of Transportation (DOT), *Consumer Airfare Report: Table 1 – Top 1,000 Contiguous State City-Pair Markets* (`data.transportation.gov`).
