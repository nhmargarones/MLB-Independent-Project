# Database schema

The database is a single SQLite file, `data/processed/mlb_attendance.db`, built by
`python -m src.db` from `sql/schema.sql`.

```mermaid
erDiagram
    teams ||--o{ games : "home_team"
    teams ||--o{ games : "away_team"
    teams ||--o{ team_seasons : "has"
    ballparks ||--o{ games : "hosts"
    ballparks ||--o{ ballpark_capacity : "has eras"

    teams {
        TEXT team_id PK "Retrosheet code (NYA, OAK, ATH...)"
        TEXT franchise_id "links relocations (OAK, ATH -> ATH)"
        TEXT team_name
        TEXT league
        TEXT division "current"
        REAL metro_pop_millions
        INT  shared_market
    }
    ballparks {
        TEXT park_id PK "Retrosheet code (BOS07...)"
        TEXT park_name
        TEXT city
        INT  opened
    }
    ballpark_capacity {
        TEXT park_id PK,FK
        INT  first_season PK
        INT  last_season
        INT  capacity
    }
    games {
        TEXT game_id PK "home + yyyymmdd + game_num"
        TEXT date
        INT  season
        INT  game_num "0 single, 1/2 doubleheader"
        TEXT day_of_week
        TEXT day_night
        TEXT home_team FK
        TEXT away_team FK
        TEXT park_id FK
        INT  home_score
        INT  away_score
        INT  attendance "NULL if not reported"
        INT  is_doubleheader
        INT  is_neutral_site
        INT  is_covid_season
    }
    team_seasons {
        TEXT team_id PK,FK
        INT  season PK
        TEXT league "season-specific (Houston moved in 2013)"
        TEXT division
        INT  wins
        INT  losses
        REAL win_pct
        REAL avg_home_attendance
    }
```

`game_features` (one row per modeling game) is also written to the database by
`python -m src.features`, as a convenience for SQL exploration. It is a derived
table, not part of the normalized core.

## Normalization choices (and why)

**One fact, one place.** Each table describes one kind of thing, and no fact is
stored twice. That's the core idea behind third normal form (3NF): every
non-key column depends on the key, the whole key, and nothing but the key.

- **`teams` is separate from `games`.** A team's market size doesn't change game to
  game. Storing it on every game row would repeat it ~2,400 times a season and
  invite inconsistencies.
- **Capacity gets its own table (`ballpark_capacity`).** Capacity is a property of a
  *park in a period*, not of a park forever: Progressive Field lost ~7,500 seats in
  2015, Tropicana Field tarped its upper deck from 2019, Rogers Centre shrank in
  2023. Putting a single `capacity` column on `ballparks` would force us to either
  lie about history or duplicate park rows. The key `(park_id, first_season)` lets
  each era be one row.
- **`team_seasons` is derived, but stored.** Wins and losses can always be recomputed
  from `games`, so strictly speaking this table is redundant. We keep it because it
  is the natural unit for many questions ("did winning teams draw more?") and it is
  rebuilt from `games` by `sql/build_team_seasons.sql` every time, so it can't drift.
  This is a deliberate, documented denormalization.
- **Division lives in two places on purpose.** `teams.division` is the *current*
  division; `team_seasons.division` is the division *that season*. Houston was in
  the NL Central in 2012 and the AL West from 2013, so "division" is really a
  team-season attribute.
- **Relocation vs. renaming.** Retrosheet gives a moved team a new code (FLO→MIA,
  OAK→ATH) but keeps the code when a team is only renamed (Indians→Guardians is CLE
  throughout). `franchise_id` is what ties a franchise's history together, and it's
  what the features and models group by.
- **Missing attendance is `NULL`, never 0.** A `CHECK (attendance IS NULL OR attendance > 0)`
  constraint enforces it. Zero would silently drag averages down; `NULL` is ignored
  by `AVG()` and forces us to decide explicitly what to do with it.
- **Neutral-site games stay in `games`.** They're real games that count in the
  standings (so they feed win %), but they're flagged and excluded from attendance
  modeling.

## SQLite vs. MySQL

See [decisions.md](decisions.md#1-database-sqlite-vs-mysql). The SQL is
plain enough to run on MySQL by changing `DB_URL` in `src/config.py` (the one
SQLite-specific piece is `PRAGMA foreign_keys`).
