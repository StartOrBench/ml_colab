# ml_colab

## NFL Fantasy Points Predictor — ML Pipeline

A PySpark-based machine learning pipeline that predicts weekly fantasy football points (PPR) for NFL skill-position players. Built and developed in Google Colab. Predictions are written to the Start or Bench API (`PUT /stats/projections/batch`) by `Upsert_Predictions.ipynb`; notebooks never connect to the database.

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
- **Algorithm:** PySpark MLlib `RandomForestRegressor` (100 trees, max depth 5, seed 42)
- **WR (`models/WR_model.ipynb`):** train seasons ≤ 2023, validation 2024, test 2025; the prediction model is then refit on all data and saved to Drive (`StartOrBench/models/WR/<date>/prediction_model`, plus an `eval_model` trained on the train split only)
- **TE, RB, QB (`models/TE_model.ipynb`, `RB_model.ipynb`, `QB_model.ipynb`):** the same split as WR (train ≤ 2023, validation 2024, test 2025). Each saves `eval_model` (train split) and `prediction_model` (refit on every season) plus `feature_cols.json` (the feature names in training order, with the training cutoffs) to `StartOrBench/models/<POS>/<MODEL_DATE>/`; set `MODEL_DATE` in the save-parameters cell. A schema-guard cell after the CSV load stops early if a column the notebook uses is missing from the exported CSVs, and the old database-write cells at the end only run with `LEGACY_DB_WRITE = True`
- **K (`models/K_model.ipynb`):** train seasons ≤ 2022, validation 2023, test 2024; does not save a model to Drive; kickers are deferred
- **Baseline comparison:** player's own 3-week PPR rolling average

### Weekly projections: `Upsert_Predictions.ipynb` (WR, TE, RB, QB)
A self-contained notebook that loads the **saved** models from Drive (it never trains) and talks only to the API. Kickers (K) are deferred; `POSITIONS = ["K"]` stops with a message.

**Parameters:** `SEASON`, `WEEK`, `POSITIONS` (default `["WR"]`; any of WR, TE, RB, QB), `MODEL_PATHS` (a dict of dated Drive folders `.../models/<POS>/<date>/prediction_model`; only the requested positions are loaded) and `DRY_RUN` (default `True`). Switch positions on one at a time: dry run, check, write, then add the next.

1. Exchanges a signed timestamp (`STATS_SERVICE_KEY`) for a short-lived SERVICE token at `POST /service-auth/token`.
2. Reads history from the ML-service-only routes `GET /ml-service/stats/weekly/{season}/recent` and, for an upcoming week, `GET /ml-service/scoreboard/{season}/{week}`. These routes accept only a SERVICE token. Each source position is fetched once per run, however many requested positions use it, and the run prints rows and approximate size per fetch.
3. Builds each position's features from the 3 most recent *valid* weeks (a finalized stat row with points, team and opponent) among the 5 weeks before `WEEK`. Features use `week < WEEK` only. Players with 1–2 valid weeks are predicted from those; players with none, a bye, or a NaN feature (for example a QB with no pass attempts) are skipped and listed with the reason.
4. Before predicting, checks each loaded model: its `numFeatures` and (TE, RB, QB) its `feature_cols.json` must match the notebook's feature list, otherwise the run stops and names the position. WR may lack the file (`WR_model.ipynb` does not write one) and only the count is checked.
5. Predicts with one Spark `transform` per position, shows a top-10 chart per position, and for a played week prints the RMSE of the model against the player's own rolling-average baseline (overall and by 3/2/1 weeks of history).
6. With `DRY_RUN = False`, writes `projPoints` only, for all requested positions in one combined list, in chunks of 500, to `PUT /stats/projections/batch`. `actualPoints` is never sent (the ETL pipeline owns it). Re-running a week overwrites that week's `projPoints`.

**Sources per position** (API weekly rows fetched by position):

| Position | Features | Fetches |
|---|---|---|
| WR | 14: receiving form, WR-defense allowed, team QB passing | WR, QB |
| TE | 14: the WR set on TE rows | TE, QB |
| RB | 17: rushing and receiving form, RB-defense allowed, team rush (RB rows only), team QB passing | RB, QB |
| QB | 14: completion %, sack rate, passing and rushing form, QB-defense allowed, WR+TE points (receiver proxy) | QB, WR, TE |

`SEASON` and `WEEK` are set by hand in the parameters cell, so past weeks can be backfilled one at a time.

**Training vs serving differences (known):** training used `rowsBetween(-3,-1)` over each player's prior rows in a season with no lookback limit, while serving takes the 3 most recent valid rows within a 5-week lookback and allows fewer than 3; the team and opponent aggregates in training also had no lookback cap, so serving can rest on fewer team-weeks; training counted rows with a null `fantasyPointsPpr`, serving does not count them as a valid week; serving only sees finalized `REG` rows (a game-day box score appears after the nightly final-stats job); the team-QB feature (WR, TE, RB) uses, per team and week, the QB row with the most pass attempts where training averaged over all QB rows; `position` and names come from the API. The saved `prediction_model` is trained through 2025, so the RMSE table is meaningful only for 2026 weeks. Predictions are made for every player with a valid week, including backups who may not play, and a player with no `WEEK` row uses the team of their latest valid row, which is stale right after a trade. The notebook's RMSE table is split by weeks of history so the effect is visible.

The `models/*_model.ipynb` notebooks still contain their older `predict_<pos>()` demo cells; the direct-database write cells in them only run with `LEGACY_DB_WRITE = True` and need the `RAILWAY_PUBLIC_URL` secret. `Upsert_Predictions.ipynb` replaces that write path.

---

## Usage

Run cells top to bottom in any Jupyter environment. Developed and tested in Google Colab.

**Dependencies installed by the notebooks:**
- `pyspark`, `findspark`, `requests`, `pandas >= 2.0` (`Upsert_Predictions.ipynb`)
- `nflreadpy` (from nflverse GitHub) for `NFL_Stats.ipynb` and the model notebooks
- `psycopg2-binary` (model notebooks only, for their older database write cells)

**Colab secrets for `Upsert_Predictions.ipynb`:**
- `STATS_SERVICE_KEY`: the HMAC key shared with the API, never printed
- `SOB_API_URL`: the API base URL; it must be https (or http to localhost), otherwise the notebook refuses to send anything
- Google Drive must be mounted so the saved model can be read

**Colab secret for the model notebooks' older database cells:** `RAILWAY_PUBLIC_URL` — PostgreSQL connection string for the Railway-hosted DB.

---

## Current State

How far each notebook has been run is only as known to the operator: the WR model is the most complete and the others are unfinished.

| Notebook | Position | Feature groups | Status |
|---|---|---|---|
| `models/WR_model.ipynb` | WR | player receiving form, WR-defense allowed, team QB context | Most complete; trains, evaluates and saves the model to Drive |
| `models/RB_model.ipynb` | RB | player rush+rec form, RB-defense allowed, team rush context, team QB context | Edited to train and save its models (split ≤ 2023 / 2024 / 2025); not yet run in Colab |
| `models/QB_model.ipynb` | QB | completion %, sack rate (pressure proxy), passing+rushing form, QB-defense allowed, receiver-corps PPR proxy | Edited to train and save its models, using the nflreadpy names `passing_interceptions` and `sacks_suffered` (re-run `NFL_Stats.ipynb` or the notebook's export cell so the CSVs have them); not yet run in Colab |
| `models/TE_model.ipynb` | TE | player receiving form, **TE-specific** defense allowed, team QB context | Edited to train and save its models (split ≤ 2023 / 2024 / 2025); not yet run in Colab |
| `models/K_model.ipynb` | K | FG/XP form, FG%, **team offensive TDs** (opportunity proxy — see note below) | Built; not confirmed run against live data |
| `evaluations/WR_evaluate.ipynb` | WR | model evaluation from the saved Drive model | Works for WR |
| `evaluations/QB_evaluate.ipynb`, `RB_evauate.ipynb`, `TE_evaluate.ipynb` | QB, RB, TE | none yet | Byte-identical copies of `WR_evaluate.ipynb` (same checksum) that still load the WR model; to be adapted per position. Note the `RB_evauate` filename spelling |
| `NFL_Stats.ipynb` | all | pulls 2020–2025 player stats from nflverse into Drive | Data ingestion |
| `Upsert_Predictions.ipynb` | WR, TE, RB, QB | each position's model features, built from the API | Spec-driven (per-position specs); WR verified live, TE/RB/QB pending live dry runs; see "Weekly projections" above |

The TE, RB and QB notebooks mirror WR's structure (same hyperparameters and split, a `predict_<pos>()` demo, and a direct-database write cell that is off by default). `K_model.ipynb` still has the older ≤ 2022 / 2023 / 2024 split and no save cells.

**K notebook data gap:** the roadmap called for distance-bucketed FG% and game context (dome/outdoor, wind, score differential). None of that is in the current `nflreadpy.load_player_stats` pull — it would need a schedule/weather join that doesn't exist yet. `models/K_model.ipynb` uses the FG/XP columns that are actually available, plus a team-offensive-TDs rolling average as an opportunity-volume proxy, and flags the gap in a markdown cell rather than fabricating columns.

**QB notebook data gap:** true EPA and pressure rate need play-by-play data, which this pipeline doesn't ingest. `models/QB_model.ipynb` uses sack rate (`sacks / (attempts + sacks)`) as the pressure/OL-quality proxy instead, and a team WR+TE rolling-PPR average as the receiver-quality proxy.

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
├── NFL_Stats.ipynb           # nflverse pull -> Drive CSVs (nfl_stats/YEAR/WEEK/HOME_vs_AWAY.csv)
├── Upsert_Predictions.ipynb  # weekly projections (WR, TE, RB, QB): saved models -> API (standalone)
├── models/
│   ├── WR_model.ipynb        # WR train/evaluate/save (most complete)
│   ├── RB_model.ipynb        # trains + saves models; not yet run in Colab
│   ├── QB_model.ipynb        # trains + saves models; not yet run in Colab
│   ├── TE_model.ipynb        # trains + saves models; not yet run in Colab
│   └── K_model.ipynb         # built, not confirmed run
├── evaluations/              # WR_evaluate.ipynb + identical copies for QB/RB/TE (RB_evauate.ipynb)
└── README.md
```

---

## Authors

Jacek Hacking
