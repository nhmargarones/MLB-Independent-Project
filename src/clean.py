"""Phase 2a: clean the raw game logs and attach reference data.

Every decision here is a judgment call, so each one is written down:

1. Missing attendance. Retrosheet leaves attendance blank when it wasn't
   reported (every 2020 game, and a handful of others, often the second game
   of a single-admission doubleheader where one crowd saw both games). Blank
   and 0 both become NaN. We never impute attendance; those rows simply can't
   be used as training targets.
2. Doubleheaders. Kept, but flagged with `is_doubleheader`, because a
   doubleheader crowd behaves differently (often a makeup date).
3. Neutral sites. London, Mexico City, Seoul, Tokyo, Field of Dreams, the
   Little League Classic, etc. A game is "neutral" if it was not played in the
   home team's primary park for that season (the park where it played the most
   home games). Those games are flagged and excluded from modeling, since the
   "home" team's fans aren't the ones buying tickets.
4. Relocated / renamed franchises. Retrosheet changes the team code when a
   team moves (FLO -> MIA in 2012, OAK -> ATH in 2025) but not when it's renamed
   (Cleveland stayed CLE). `franchise_id` links all codes of one franchise.
5. COVID seasons. 2020 (no fans) and 2021 (capacity limits) are flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Houston was in the NL Central in 2012, then moved to the AL West.
DIVISION_EXCEPTIONS = {("HOU", 2011): ("NL", "NL Central"), ("HOU", 2012): ("NL", "NL Central")}


def load_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = pd.read_csv(config.REFERENCE_DIR / "teams.csv")
    parks = pd.read_csv(config.REFERENCE_DIR / "ballparks.csv")
    return teams, parks


def team_divisions(team_ids: pd.Series, seasons: pd.Series, teams: pd.DataFrame) -> list[str]:
    """Division for each (team, season), honoring realignment exceptions."""
    current = teams.set_index("team_id")["division"].to_dict()
    return [
        DIVISION_EXCEPTIONS.get((t, s), (None, current[t]))[1]
        for t, s in zip(team_ids, seasons)
    ]


def add_primary_park(games: pd.DataFrame) -> pd.DataFrame:
    """Flag games played away from the home team's usual park that season."""
    primary = (
        games.groupby(["season", "home_team"])["park_id"]
        .agg(lambda s: s.value_counts().idxmax())
        .rename("primary_park_id")
        .reset_index()
    )
    games = games.merge(primary, on=["season", "home_team"], how="left")
    games["is_neutral_site"] = games["park_id"] != games["primary_park_id"]
    return games


def expand_park_seasons(parks: pd.DataFrame) -> pd.DataFrame:
    """One row per (park, season) from the first_season..last_season ranges."""
    rows = [
        {"park_id": r.park_id, "season": season, "capacity": r.capacity, "opened": r.opened}
        for r in parks.itertuples()
        for season in range(r.first_season, r.last_season + 1)
    ]
    out = pd.DataFrame(rows)
    assert not out.duplicated(["park_id", "season"]).any(), "overlapping capacity eras"
    return out


def attach_capacity(games: pd.DataFrame, parks: pd.DataFrame) -> pd.DataFrame:
    """Join the park's capacity *for that season* (capacities change over time).

    Neutral sites and pre-2012 seasons have no reference row and get NaN.
    """
    return games.merge(expand_park_seasons(parks), on=["park_id", "season"], how="left")


def clean_games(raw: pd.DataFrame) -> pd.DataFrame:
    teams, parks = load_reference()
    df = raw.copy()

    # 1. Missing attendance: blank or zero -> NaN.
    df["attendance"] = df["attendance"].astype("float")
    df.loc[df["attendance"] <= 0, "attendance"] = np.nan

    # 2. Doubleheaders.
    df["is_doubleheader"] = df["game_num"] > 0

    # 3. Neutral sites.
    df = add_primary_park(df)

    # 4. Franchise IDs and divisions.
    fran = teams.set_index("team_id")["franchise_id"]
    df["home_franchise"] = df["home_team"].map(fran)
    df["away_franchise"] = df["away_team"].map(fran)
    df["home_division"] = team_divisions(df["home_team"], df["season"], teams)
    df["away_division"] = team_divisions(df["away_team"], df["season"], teams)

    # 5. COVID flags.
    df["is_covid_season"] = df["season"].isin(config.COVID_EXCLUDED)

    df = attach_capacity(df, parks)
    df["pct_capacity"] = df["attendance"] / df["capacity"]

    # Game outcome (used later to compute *pre-game* records, never as a feature itself).
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    # The rare tie/suspended game shouldn't count as a home win or loss.
    df.loc[df["home_score"] == df["away_score"], "home_win"] = np.nan

    df = df.sort_values(["date", "home_team", "game_num"]).reset_index(drop=True)
    assert df["game_id"].is_unique, "duplicate game_id after cleaning"
    return df


def cleaning_report(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of each data issue by season, for the README / sanity checks."""
    return df.groupby("season").agg(
        games=("game_id", "size"),
        missing_attendance=("attendance", lambda s: s.isna().sum()),
        doubleheader_games=("is_doubleheader", "sum"),
        neutral_site_games=("is_neutral_site", "sum"),
        avg_attendance=("attendance", "mean"),
    ).round(0)


if __name__ == "__main__":
    from src.ingest import load_all
    games = clean_games(load_all())
    print(cleaning_report(games).to_string())
    print(games[games.is_neutral_site][["date", "home_team", "away_team", "park_id", "attendance"]].tail(10))
