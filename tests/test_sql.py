"""The SQL that builds team_seasons should agree with a pandas recount."""
import pandas as pd
from sqlalchemy import create_engine, text

from src import config
from src.clean import load_reference
from src.db import GAME_COLUMNS, run_sql_file


def test_team_seasons_sql_matches_pandas(clean, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    run_sql_file(engine, config.SQL_DIR / "schema.sql")
    teams, parks = load_reference()
    games = clean[GAME_COLUMNS].copy()
    games["date"] = games["date"].dt.strftime("%Y-%m-%d")
    for c in ["is_doubleheader", "is_neutral_site", "is_covid_season"]:
        games[c] = games[c].astype(int)
    with engine.begin() as conn:
        teams.to_sql("teams", conn, if_exists="append", index=False)
        parks.drop_duplicates("park_id")[["park_id", "park_name", "city", "opened"]].to_sql(
            "ballparks", conn, if_exists="append", index=False)
        games.to_sql("games", conn, if_exists="append", index=False)
    run_sql_file(engine, config.SQL_DIR / "build_team_seasons.sql")

    with engine.connect() as conn:
        ts = pd.read_sql(text("SELECT team_id, season, wins, games FROM team_seasons"), conn)
    home_w = clean.assign(w=clean.home_score > clean.away_score).groupby(["home_team", "season"])["w"].sum()
    away_w = clean.assign(w=clean.away_score > clean.home_score).groupby(["away_team", "season"])["w"].sum()
    expected = home_w.rename_axis(["team_id", "season"]).add(
        away_w.rename_axis(["team_id", "season"]), fill_value=0)
    got = ts.set_index(["team_id", "season"])["wins"]
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index().astype(int), check_names=False)
