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
- `predict_<pos>(player_name, season, week)` — single-player prediction with console output (`predict_wr`, `predict_rb`, `predict_qb`, `predict_te`, `predict_k`)
- Batch mode: pulls all players at that position from the `nfl_players` DB table, runs predictions, and updates `nfl_player_projected_stats.proj_points` for the target week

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

**All five position notebooks are code-complete, following the WR blueprint:**
- Data pull → feature engineering → rolling windows → model training → single-player demo → batch DB write

| Notebook | Position | Feature groups | Status |
|---|---|---|---|
| `WR_ml_apr_21.ipynb` | WR | player receiving form, WR-defense allowed, team QB context | Trained & evaluated (RMSE vs. baseline) |
| `RB_ml_apr_21.ipynb` | RB | player rush+rec form, RB-defense allowed, team rush context, team QB context | Built, not yet executed against live data |
| `QB_ml.ipynb` | QB | completion %, sack rate (pressure proxy), passing+rushing form, QB-defense allowed, receiver-corps PPR proxy | Built, not yet executed against live data |
| `TE_ml.ipynb` | TE | player receiving form, **TE-specific** defense allowed, team QB context | Built, not yet executed against live data |
| `K_ml.ipynb` | K | FG/XP form, FG%, **team offensive TDs** (opportunity proxy — see note below) | Built, not yet executed against live data |

None of the four newer notebooks have been run in Colab yet — they need a live Spark session, `nflreadpy` pull, and the `RAILWAY_PUBLIC_URL` secret to produce real RMSE numbers. Structurally they mirror WR/RB: same `RandomForestRegressor` hyperparameters, same 2020–2022/2023/2024 train/val/test split, same `predict_<pos>()` + batch-DB-write cells.

**K notebook data gap:** the roadmap called for distance-bucketed FG% and game context (dome/outdoor, wind, score differential). None of that is in the current `nflreadpy.load_player_stats` pull — it would need a schedule/weather join that doesn't exist yet. `K_ml.ipynb` uses the FG/XP columns that are actually available, plus a team-offensive-TDs rolling average as an opportunity-volume proxy, and flags the gap in a markdown cell rather than fabricating columns.

**QB notebook data gap:** true EPA and pressure rate need play-by-play data, which this pipeline doesn't ingest. `QB_ml.ipynb` uses sack rate (`sacks / (attempts + sacks)`) as the pressure/OL-quality proxy instead, and a team WR+TE rolling-PPR average as the receiver-quality proxy.

---

## Roadmap

### Stage 1 — Complete Remaining Positions ✅ notebooks built
Follow the WR blueprint for each remaining position:
- **RB:** rush yards, carries, rush TDs, target share (receiving role), team rush context as an OL-strength proxy — *done*
- **TE:** mirrors WR feature set with TE-specific defensive coverage metrics — *done*
- **QB:** completion %, sack rate as pressure proxy, receiver-corps PPR as receiver-quality proxy — *done* (EPA/true pressure rate deferred, needs play-by-play data)
- **K:** FG/XP form + team-offensive-TDs opportunity proxy — *done* (distance-bucketed FG% and weather/dome context deferred, needs a schedule/weather data source)

Next up: run each new notebook end-to-end in Colab to get real RMSE-vs-baseline numbers, the same way WR was validated.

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
├── WR_ml_apr_21.ipynb   # WR pipeline — trained & evaluated
├── RB_ml_apr_21.ipynb   # RB pipeline — built, not yet executed
├── QB_ml.ipynb          # QB pipeline — built, not yet executed
├── TE_ml.ipynb          # TE pipeline — built, not yet executed
├── K_ml.ipynb           # K pipeline — built, not yet executed
├── nfl_stats/           # Raw CSVs: YEAR/WEEK/HOME_vs_AWAY.csv (gitignored)
└── README.md
```

---

## Authors

Jacek Hacking
