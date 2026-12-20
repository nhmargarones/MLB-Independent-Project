# MLB Attendance Forecasting & Analysis

What fills a ballpark? This project builds a reproducible pipeline over **15 seasons of
MLB game logs (~35,000 games)**, stores them in a normalized SQL database, engineers
leakage-free pre-game features, and models per-game attendance with regression,
gradient boosting, and a **hierarchical Bayesian model** in PyMC.

**Headline results** (test set = every 2024–25 game, models trained on 2012–2023):

- **Who the team is matters most.** Franchise, market and ballpark explain more than
  anything that changes game to game. Market size alone is a weak, uncertain predictor
  (+9% per SD of metro population, 95% CI −4% to +25%): brand and history matter
  beyond population (St. Louis, a mid-size market, averages 40k).
- **Schedule is as powerful as winning.** Saturdays draw **+33%** vs. Wednesdays, Fridays
  and Sundays about +21%. July is about +20% vs. April. Home openers are about +75%.
- **Team performance matters, with a lag.** +10 points of current win % ≈ **+8%**
  attendance (95% CI 5.5–10.4%). +10 points of *last season's* win % ≈ **+12%**
  (9–14%), consistent with season-ticket and advance sales.
- **Opponent quality matters much less than expected.** +10 points of opponent win %
  ≈ +2%. Star power (a visiting team's road draw) and interleague games (Yankees,
  Dodgers, Cubs visits) matter more, at about +7% each.
- **Fan bases differ a lot in how much winning moves them.** Cleveland, Cincinnati,
  Seattle and Toronto gain ~17% per 10 win-% points; Boston, the Yankees, Arizona and
  the Angels ~0–2%. Teams that sell out often tend to be less sensitive (correlation
  −0.41 between a team's sellout rate and its sensitivity): a full park can't get
  fuller, so demand shows up in price instead. It isn't the whole story (Arizona rarely
  sells out and is also insensitive).
- **Forecasting:** gradient boosting cut mean absolute error from **5,424 fans** per game
  ("same as last season" baseline) to **3,647** (−33%). Linear and Bayesian models
  improve on the baseline only slightly; they miss team-specific schedule effects and
  the capacity ceiling.

Full write-up: **[docs/findings.md](docs/findings.md)**.

![Attendance by season](reports/figures/01_attendance_by_season.png)

---

## Repository layout

```
data/
  raw/              Retrosheet game logs (downloaded, gitignored)
  processed/        SQLite DB, feature cache, predictions (gitignored)
  reference/        hand-curated ballpark capacities & team market data (committed)
sql/
  schema.sql        tables, keys, constraints
  build_team_seasons.sql
  queries/          analysis queries (results saved to reports/results/sql/)
src/
  config.py         paths, seasons, train/test split
  ingest.py         download + parse Retrosheet game logs
  clean.py          missing attendance, doubleheaders, neutral sites, relocations
  db.py             load SQLite via SQLAlchemy, run SQL queries
  features.py       leakage-free pre-game features
  eda.py            exploratory figures
  models/
    baseline.py     naive baselines
    regression.py   OLS (fixed effects), ridge, gradient boosting
    bayesian.py     hierarchical Bayesian model (PyMC)
  compare.py        one table/chart for all models
tests/              leakage, duplicate, cleaning and SQL tests (pytest)
reports/
  figures/          all charts
  results/          metrics, coefficients, posterior summaries
docs/               design decisions, schema/ERD, Bayesian model, findings, exercises
notebooks/          walkthrough notebook
```

## How to reproduce

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make all        # or run the steps below one by one
make test       # 14 tests, ~2 seconds, no download needed
```

| Step | Command | Time |
|---|---|---|
| Download game logs | `python -m src.ingest` | ~10 s |
| Build SQLite DB + run SQL queries | `python -m src.db` | ~5 s |
| Build features | `python -m src.features` | ~5 s |
| EDA figures | `python -m src.eda` | ~10 s |
| Baselines, OLS, ridge, boosting | `python -m src.models.regression` | ~30 s |
| Bayesian model | `python -m src.models.bayesian` | ~10–15 min |
| Censored sensitivity run | `python -m src.models.bayesian --censored` | ~15–25 min |
| Compare all models | `python -m src.compare` | ~2 s |

The Bayesian model uses the [nutpie](https://github.com/pymc-devs/nutpie) sampler when
it's installed (it is in `requirements.txt`) and falls back to PyMC's default otherwise.

## Data

- **Game logs:** [Retrosheet](https://www.retrosheet.org) game logs, 2011–2025, downloaded
  from the Chadwick Baseball Bureau's GitHub mirror. One row per game: date, teams,
  park, day/night, doubleheader number, score, attendance.
- **Reference data** (`data/reference/`): ballpark capacities by era, opening years,
  metro-area populations, divisions. Hand-curated from public sources and **approximate**.
- **Scope:** regular season, home team's primary park. 2020 (no fans) and 2021
  (capacity limits) are excluded from modeling. Neutral-site games (London, Seoul,
  Mexico City, Field of Dreams, ...) are excluded. 28,974 games are modeled.

## Methods

1. **Database.** Normalized SQLite schema (teams, ballparks, capacity eras, games,
   team-seasons). ERD and normalization reasoning: [docs/schema.md](docs/schema.md).
2. **Cleaning.** Missing attendance stays `NULL` (never imputed), doubleheaders and
   neutral sites are flagged, relocated franchises (FLO→MIA, OAK→ATH) are linked.
3. **Features** (all known before first pitch): shrunk current win %, last season's win %,
   last-10 form, games behind, late-season race flags, opponent win % and road draw,
   rivalry, interleague, day of week, month, day/night, home opener, doubleheader,
   capacity, stadium age, new-park honeymoon, market size. Leakage is unit-tested.
4. **Models.** Two naive baselines; OLS with team and season fixed effects and
   clustered standard errors; ridge; gradient boosting (with and without last season's
   attendance); hierarchical Bayesian Student-t model with partially pooled team
   baselines (explained by market size), team-specific win sensitivity, and team-season
   shocks. Time-based split, hyperparameters tuned on a validation season.
   Details: [docs/bayesian_model.md](docs/bayesian_model.md), [docs/decisions.md](docs/decisions.md).

## Results

| Model | Test MAE (fans/game) | MAPE |
|---|---:|---:|
| Baseline: team historical average | 6,632 | 28.8% |
| Baseline: last season's average | 5,424 | 22.5% |
| OLS (team + season fixed effects) | 5,222 | 19.3% |
| Ridge | 5,236 | 19.3% |
| Bayesian hierarchical | 5,154 | 19.2% |
| Gradient boosting | 4,207 | 15.7% |
| **Gradient boosting + last season's attendance** | **3,647** | **13.8%** |

*Excludes the 2025 A's and Rays games in temporary minor-league parks; including them
changes little (see `reports/results/all_model_metrics.csv`).*

![Model comparison](reports/figures/09_model_comparison.png)
![Effects](reports/figures/08_ols_effects.png)
![Team win sensitivity](reports/figures/13_team_win_sensitivity.png)

## Limitations

- No promotions, weather, ticket prices, or star-player data: all plausibly important.
- Attendance is reported "tickets distributed", not people through the turnstile.
- Capacities and market sizes are hand-entered approximations; listed capacity is
  often exceeded (standing room).
- Sellouts censor demand (16% of games are at ≥95% of listed capacity). The main
  Bayesian model doesn't fully capture this ceiling; see the posterior predictive check.
- Two test seasons, one of which had two teams in temporary parks.

## Learn more

- [docs/findings.md](docs/findings.md): plain-English findings for a business audience
- [docs/decisions.md](docs/decisions.md): every design choice, the alternatives, and why
- [docs/bayesian_model.md](docs/bayesian_model.md): the model, priors, diagnostics
- [docs/exercises.md](docs/exercises.md): extensions to build yourself

---

*The information used here was obtained free of charge from and is copyrighted by
Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".*
