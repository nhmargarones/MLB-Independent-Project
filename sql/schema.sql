-- MLB attendance database schema (SQLite).
-- See docs/schema.md for the ERD and the reasoning behind each table.
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS game_features;
DROP TABLE IF EXISTS team_seasons;
DROP TABLE IF EXISTS games;
DROP TABLE IF EXISTS ballpark_capacity;
DROP TABLE IF EXISTS ballparks;
DROP TABLE IF EXISTS teams;

-- One row per Retrosheet team code. Relocated teams get a new code but share a franchise_id.
CREATE TABLE teams (
    team_id            TEXT PRIMARY KEY,      -- Retrosheet code, e.g. 'NYA'
    franchise_id       TEXT NOT NULL,         -- stable across moves, e.g. OAK/ATH -> 'ATH'
    team_name          TEXT NOT NULL,
    city               TEXT,
    league             TEXT NOT NULL,         -- current league
    division           TEXT NOT NULL,         -- current division (season-specific copy lives in team_seasons)
    metro_pop_millions REAL,
    shared_market      INTEGER NOT NULL DEFAULT 0
);

-- Every park that hosted a game, including one-off neutral sites.
CREATE TABLE ballparks (
    park_id    TEXT PRIMARY KEY,              -- Retrosheet park code, e.g. 'BOS07'
    park_name  TEXT,
    city       TEXT,
    opened     INTEGER                        -- year opened (NULL for neutral sites)
);

-- Capacity changes over time (renovations, tarps), so it gets its own table
-- keyed by (park, first season of that capacity era).
CREATE TABLE ballpark_capacity (
    park_id      TEXT NOT NULL REFERENCES ballparks(park_id),
    first_season INTEGER NOT NULL,
    last_season  INTEGER NOT NULL,
    capacity     INTEGER NOT NULL,
    PRIMARY KEY (park_id, first_season),
    CHECK (last_season >= first_season)
);

-- One row per game. Only facts about the game itself; anything derivable
-- (capacity, win %) is joined or computed, not stored twice.
CREATE TABLE games (
    game_id         TEXT PRIMARY KEY,         -- home team + yyyymmdd + game_num
    date            TEXT NOT NULL,            -- ISO yyyy-mm-dd
    season          INTEGER NOT NULL,
    game_num        INTEGER NOT NULL,         -- 0 single, 1/2 doubleheader
    day_of_week     TEXT NOT NULL,
    day_night       TEXT,                     -- 'D' or 'N'
    home_team       TEXT NOT NULL REFERENCES teams(team_id),
    away_team       TEXT NOT NULL REFERENCES teams(team_id),
    park_id         TEXT NOT NULL REFERENCES ballparks(park_id),
    home_team_game  INTEGER,
    away_team_game  INTEGER,
    home_score      INTEGER,
    away_score      INTEGER,
    attendance      INTEGER,                  -- NULL when not reported
    duration_min    INTEGER,
    is_doubleheader INTEGER NOT NULL,
    is_neutral_site INTEGER NOT NULL,
    is_covid_season INTEGER NOT NULL,
    CHECK (home_team <> away_team),
    CHECK (attendance IS NULL OR attendance > 0)
);
CREATE INDEX idx_games_home_season ON games(home_team, season);
CREATE INDEX idx_games_away_season ON games(away_team, season);
CREATE INDEX idx_games_date ON games(date);

-- Season summary per team, built from `games` by sql/build_team_seasons.sql.
CREATE TABLE team_seasons (
    team_id             TEXT NOT NULL REFERENCES teams(team_id),
    season              INTEGER NOT NULL,
    league              TEXT NOT NULL,
    division            TEXT NOT NULL,
    games               INTEGER NOT NULL,
    wins                INTEGER NOT NULL,
    losses              INTEGER NOT NULL,
    win_pct             REAL NOT NULL,
    runs_scored         INTEGER NOT NULL,
    runs_allowed        INTEGER NOT NULL,
    home_games_with_att INTEGER,
    avg_home_attendance REAL,
    PRIMARY KEY (team_id, season)
);
