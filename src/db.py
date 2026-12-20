"""Phase 1b: load cleaned data into SQLite with SQLAlchemy, then run SQL queries.

Why SQLite (and not MySQL)? See docs/decisions.md. Short version: the whole
database is one file, so anyone who clones the repo can rebuild it with no
server. All SQL here is standard enough to port to MySQL/Postgres by changing
DB_URL in src/config.py.

Run:  python -m src.db
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src import config
from src.clean import clean_games, load_reference
from src.ingest import download_park_names, load_all

GAME_COLUMNS = [
    "game_id", "date", "season", "game_num", "day_of_week", "day_night",
    "home_team", "away_team", "park_id", "home_team_game", "away_team_game",
    "home_score", "away_score", "attendance", "duration_min",
    "is_doubleheader", "is_neutral_site", "is_covid_season",
]


def get_engine(url: str = config.DB_URL) -> Engine:
    return create_engine(url)


def run_sql_file(engine: Engine, path) -> None:
    """Execute a .sql file that may contain several statements."""
    sql = open(path).read()
    raw = engine.raw_connection()  # sqlite3's executescript handles multi-statement files
    try:
        raw.executescript(sql)
        raw.commit()
    finally:
        raw.close()


def build_ballparks(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, parks = load_reference()
    retro = pd.read_csv(download_park_names())
    used = pd.DataFrame({"park_id": sorted(games["park_id"].unique())})
    names = retro.rename(columns={"PARKID": "park_id", "NAME": "retro_name", "CITY": "retro_city"})
    ours = parks.drop_duplicates("park_id")[["park_id", "park_name", "city", "opened"]]
    ballparks = used.merge(ours, on="park_id", how="left").merge(
        names[["park_id", "retro_name", "retro_city"]], on="park_id", how="left")
    ballparks["park_name"] = ballparks["park_name"].fillna(ballparks["retro_name"])
    ballparks["city"] = ballparks["city"].fillna(ballparks["retro_city"])
    capacity = parks[["park_id", "first_season", "last_season", "capacity"]]
    return ballparks[["park_id", "park_name", "city", "opened"]], capacity


def build_database(engine: Engine | None = None) -> Engine:
    engine = engine or get_engine()
    games = clean_games(load_all())
    teams, _ = load_reference()
    ballparks, capacity = build_ballparks(games)

    run_sql_file(engine, config.SQL_DIR / "schema.sql")
    out = games[GAME_COLUMNS].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    for col in ["is_doubleheader", "is_neutral_site", "is_covid_season"]:
        out[col] = out[col].astype(int)

    # Load parents before children so foreign keys are satisfied.
    with engine.begin() as conn:
        teams.to_sql("teams", conn, if_exists="append", index=False)
        ballparks.to_sql("ballparks", conn, if_exists="append", index=False)
        capacity.to_sql("ballpark_capacity", conn, if_exists="append", index=False)
        out.to_sql("games", conn, if_exists="append", index=False, chunksize=5000)
    run_sql_file(engine, config.SQL_DIR / "build_team_seasons.sql")
    return engine


def run_queries(engine: Engine) -> dict[str, pd.DataFrame]:
    """Run every sql/queries/*.sql file and save each result as CSV."""
    out_dir = config.RESULTS_DIR / "sql"
    out_dir.mkdir(exist_ok=True)
    results = {}
    for path in sorted((config.SQL_DIR / "queries").glob("*.sql")):
        with engine.connect() as conn:
            df = pd.read_sql(text(path.read_text()), conn)
        df.to_csv(out_dir / f"{path.stem}.csv", index=False)
        results[path.stem] = df
    return results


def read_table(name: str, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM {name}"), conn)


if __name__ == "__main__":
    eng = build_database()
    with eng.connect() as conn:
        for t in ["teams", "ballparks", "ballpark_capacity", "games", "team_seasons"]:
            n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
            print(f"{t:18s} {n:>7,} rows")
    res = run_queries(eng)
    for name, df in res.items():
        print(f"\n== {name} ==\n{df.head(12).to_string(index=False)}")
