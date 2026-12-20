# Design decisions

Each real choice in the project, the options considered, what was picked, and why.
If you'd choose differently, the "how to change it" line says where.

---

## 1. Database: SQLite vs. MySQL

| Option | Pros | Cons |
|---|---|---|
| **SQLite** (chosen) | One file, zero setup; anyone who clones the repo can rebuild it; Python ships with it | Single writer; fewer types; no users/permissions |
| MySQL | "Real" server DB; you already have Workbench; closer to industry setups | Reviewers must install and configure a server to reproduce anything |
| Postgres | Best SQL feature set (window functions, strict types) | Same setup cost as MySQL |

**Why SQLite:** the quality bar is "someone can clone the repo and run it end to end."
The data is ~35k rows, far below any limit where SQLite struggles. Everything goes
through SQLAlchemy, so switching is a one-line change.

**How to change it:** set `DB_URL` in `src/config.py` to e.g.
`mysql+pymysql://user:pass@localhost/mlb` and `pip install pymysql`. Remove the
`PRAGMA` line from `sql/schema.sql`; replace `executescript` in `src/db.py` with
statement-by-statement execution.

## 2. Data source: Retrosheet vs. pybaseball

| Option | Pros | Cons |
|---|---|---|
| **Retrosheet game logs** (chosen) | One row per game, 161 documented fields, attendance, park ID, day/night, doubleheader number; stable file format back to 1871 | Raw CSV without headers; we map column positions ourselves |
| pybaseball `schedule_and_record` | Friendly DataFrames, includes attendance | Scrapes Baseball-Reference page by page (rate limits, breaks when the site changes) |

**Why Retrosheet:** stable, documented, fast to download (one file per season), and
it has the park ID we need to detect neutral sites. Files come from the Chadwick
Baseball Bureau's GitHub mirror of Retrosheet. Column positions were verified against
the official field guide (https://www.retrosheet.org/gamelogs/glfields.txt) and by
checking real rows (e.g. 2023-03-30 MIL @ CHN at CHI11, attendance 36,054).

## 3. Seasons

- **2012–2025.** 2012 is the first season of the two-wild-card format (which changes
  what a "playoff race" means) and the Marlins' current park. 2011 is downloaded only
  so 2012 games can use last season's record.
- **2020 excluded** (no fans; attendance is blank in Retrosheet).
- **2021 excluded from modeling** (capacity limits varied by state and month).
  It's kept in the database and visible in the season-trend chart.

## 4. Prediction target and unit of analysis

Unit: **one regular-season home game** at the home team's primary park.

| Target | Pros | Cons |
|---|---|---|
| Raw attendance | Easy to read | Effects are multiplicative, not additive; big-market noise dominates the loss |
| **log(attendance)** (chosen) | Coefficients read as % changes; variance is more stable across markets | Predictions are medians on the original scale (fine for MAE) |
| % of capacity | Directly about "how full"; natural for the sellout problem | Listed capacity is fuzzy (standing room: Petco Park regularly logs 45k+ in a 40k park), changes over time, and is hand-curated here |

We report % of capacity descriptively and use capacity for the censoring
analysis, but the model target is log attendance.

## 5. Train/test split

- Train: 2012–2019 and 2022–2023. Test: 2024–2025. **No random splits.**
- Hyperparameters (ridge alpha, boosting settings) are tuned by training on
  seasons before 2023 and scoring 2023, *then* refitting on all training seasons.
  The test seasons are touched exactly once.
- Two 2025 teams played in temporary minor-league parks (A's in Sacramento,
  Rays at Steinbrenner Field). Every metric is reported both with and without
  those games, because no model trained on the past could know about them.

## 6. Early-season win % (shrinkage)

After 3 games a team can be 3–0 (1.000) or 0–3 (.000). Raw win % is mostly noise
that early. We use

    win_pct_pre = (W + K * last_season_win_pct) / (G + K),   K = 20

This is exactly the posterior mean of a Beta-Binomial model whose prior is "last
season's win % with the weight of 20 games." Early in the year the feature
leans on last season; by midseason current results dominate. K = 20 is a judgment
call (roughly where half of a team's true talent signal shows up in its record).

## 7. Seasons the model hasn't seen

Linear and Bayesian models include a season effect (league-wide ups and downs,
e.g. the 2018–19 slump and the 2023 rule-change bump). A model can't estimate the
2024 effect from 2012–2023 data, so for test games we **carry the latest training
season's effect forward**. Trees (gradient boosting) get no season feature at all.

## 8. Likelihood for the Bayesian model

| Option | Verdict |
|---|---|
| Poisson | Variance = mean (~30,000), i.e. an SD of ~170 fans. Real game-to-game SD is thousands. Badly over-confident. |
| Negative binomial | Fixes dispersion, but effects are still on the log scale and it's slower; little gain over the next option. |
| Normal on log attendance (log-normal) | Simple, effects are % changes. But rainouts/weather produce a fat lower tail. |
| **Student-t on log attendance** (chosen) | Same interpretation as log-normal, but tails are learned (`nu`), so odd games don't drag the fit. |

## 9. The sellout ceiling (censoring)

About 16% of modeled games are at ≥95% of listed capacity. When a game sells out,
we observe "demand ≥ capacity", not demand itself. Treating those games as exact
values biases effects downward for teams that sell out a lot (a Saturday in
Boston can't show a +30% bump if the park is already full).

Options:
1. Ignore it (fine for teams that rarely sell out; biased for BOS/SF/STL/SD).
2. **Right-censor** games at ≥98% of listed capacity: the likelihood uses
   P(y ≥ cap) for those games instead of the density at y. (`--censored` option.)
3. Model % of capacity with a Beta likelihood (bounded by construction, but listed
   capacity is exceeded in ~6% of games, which a Beta can't represent).

The main model uses option 1, and option 2 is run as a sensitivity check (see
`docs/bayesian_model.md` for how the effects changed). Caveat: listed capacity is
soft (standing room), so "98% of listed capacity" is only an approximate sellout
marker.

## 10. Centered vs. non-centered hierarchy

Team effects use the **centered** form: each team has ~800 games, so the data pin
down its effect and the centered form samples well. Team-season shocks (~80 games
each, and many of them) use the **non-centered** form. This was learned the hard
way: a fully non-centered first attempt sampled very slowly.

## 11. Hand-curated reference data

Ballpark capacities, opening years, and metro populations aren't in Retrosheet.
They're in `data/reference/*.csv`, typed in from public sources and documented as
approximate. They're the weakest data in the project; see `data/reference/README.md`.
