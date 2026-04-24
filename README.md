# ml_colab

## NFL Fantasy Points Predictor — ML Pipeline

A PySpark-based machine learning pipeline that predicts weekly fantasy football points (PPR) for NFL skill-position players. Built and developed in Google Colab, with a PostgreSQL backend via Railway for live projected stats.

---

## How It Works

### Data Ingestion
- Pulls player stats (2020–2025) from [nflverse](https://github.com/nflverse/nflreadpy) via `nflreadpy`
- Filters to fantasy-relevant positions: QB, RB, WR, TE, K
- Writes raw game data to `nfl_stats/YEAR/WEEK/HOME_vs_AWAY.csv`

### Feature Engineering
The model uses **3-week rolling windows** (prior weeks only, no data leakage) across three feature groups:

| Group | Features |
|---|---|
| Player form | rec yards, targets, receptions, TDs, PPR avg, target share, WOPR, air yards share |
| Opposing defense | rec yards allowed, TDs allowed, targets allowed, PPR allowed (per WR position) |
| Team QB | passing yards avg, passing TDs avg |

### Model
- **Algorithm:** PySpark MLlib `RandomForestRegressor` (100 trees, max depth 5)
- **Train:** 2020–2022 seasons
- **Validation:** 2023
- **Test:** 2024
- **Live inference:** 2025 (current season)
- **Baseline comparison:** player's own 3-week PPR rolling average

### Inference + DB Write
- `predict_wr(player_name, season, week)` — single-player prediction with console output
- Batch mode: pulls all WRs from the `nfl_players` DB table, runs predictions, and updates `nfl_player_projected_stats.proj_points` for the target week

---

## Usage

Run cells top to bottom in any Jupyter environment. Developed and tested in Google Colab.

**Dependencies installed by the notebook:**
- `pyspark`, `findspark`
- `nflreadpy` (from nflverse GitHub)
- `psycopg2-binary`
- `pandas >= 2.0`

**Required Colab secret:** `RAILWAY_PUBLIC_URL` — PostgreSQL connection string for the Railway-hosted DB.

---

## Current State

**WR pipeline is complete end-to-end:**
- Data pull → feature engineering → rolling windows → model training → single-player demo → batch DB write

**Remaining positions (RB, TE, QB, K) are split but not yet trained/evaluated.** Each will need position-specific feature vectors and defensive strength metrics (e.g., rush yards allowed for RB, sack rate / pressure rate for QB).

---

## Roadmap

### Stage 1 — Complete Remaining Positions
Follow the WR blueprint for each remaining position:
- **RB:** rush yards, carries, rush TDs, target share (receiving role), OL strength proxy
- **TE:** mirrors WR feature set with TE-specific defensive coverage metrics
- **QB:** completion %, EPA, pressure rate, OL sack rate, receiver quality proxy
- **K:** distance-bucketed FG%, game context (dome/outdoor, wind, score differential)

Each position gets its own `RandomForestRegressor` trained on position-filtered data and its own defensive-strength rolling window.

### Stage 2 — Automated Weekly Pipeline
Automate the full cycle so projections update every week without manual notebook runs:
- Weekly cron job to fetch new stats via `nflreadpy`
- Run all position models
- Write predictions to DB
- Deployment target: **Kubernetes cluster** or an agent manager (e.g., a lightweight orchestrator like Prefect or Airflow, or a custom agent loop)

### Stage 3 — Autonomous Data Acquisition
Replace manual pulls with AI-assisted or scheduled web scrapers that can fetch injury reports, depth chart changes, and Vegas lines to enrich features beyond raw game stats.

---

## Project Structure

```
ml_colab/
├── WR_ml_apr_21.ipynb   # Main notebook (WR pipeline, complete)
├── nfl_stats/           # Raw CSVs: YEAR/WEEK/HOME_vs_AWAY.csv (gitignored)
└── README.md
```

---

## Authors

Jacek Hacking
