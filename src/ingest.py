"""Phase 1a: download Retrosheet game logs and parse them into a DataFrame.

A Retrosheet game log has one row per game and 161 unlabeled columns.
We only keep the handful we need; the positions come from the official
field guide: https://www.retrosheet.org/gamelogs/glfields.txt

Run:  python -m src.ingest
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from src import config

# Zero-based column position -> our column name.
GAMELOG_FIELDS = {
    0: "date",            # yyyymmdd
    1: "game_num",        # 0 = single game, 1/2 = first/second game of a doubleheader
    2: "day_of_week",     # Sun, Mon, ...
    3: "away_team",
    4: "away_league",
    5: "away_team_game",  # away team's game number in its season (1..162)
    6: "home_team",
    7: "home_league",
    8: "home_team_game",
    9: "away_score",
    10: "home_score",
    11: "length_outs",
    12: "day_night",      # D or N
    16: "park_id",
    17: "attendance",
    18: "duration_min",
}


def download_season(season: int, force: bool = False) -> Path:
    """Download one season's game log to data/raw/GL{season}.TXT (cached)."""
    dest = config.RAW_DIR / f"GL{season}.TXT"
    if dest.exists() and not force:
        return dest
    # The mirror is inconsistent about upper/lower case file names.
    for name in (f"GL{season}.TXT", f"gl{season}.txt"):
        url = config.GAMELOG_URL.format(season=season, name=name)
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if resp.status_code == 200:
                dest.write_bytes(resp.content)
                return dest
            break  # 404: try the other file name
    raise RuntimeError(f"Could not download the game log for {season}")


def download_park_names(force: bool = False) -> Path:
    """Retrosheet's park list, used to name one-off neutral sites (London, Seoul, ...)."""
    dest = config.RAW_DIR / "retrosheet_ballparks.csv"
    if not dest.exists() or force:
        resp = requests.get(config.PARKS_URL, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return dest


def parse_gamelog(path) -> pd.DataFrame:
    """Read one game-log file and return the columns we care about."""
    df = pd.read_csv(
        path,
        header=None,
        usecols=list(GAMELOG_FIELDS),
        dtype=str,
        keep_default_na=False,
    )
    df.columns = [GAMELOG_FIELDS[c] for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for col in ["game_num", "away_team_game", "home_team_game", "away_score",
                "home_score", "length_outs", "duration_min", "attendance"]:
        # Blank attendance means "not recorded"; keep it as missing, not 0.
        df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce").astype("Int64")
    df["season"] = df["date"].dt.year
    return df


def load_all(seasons=config.SEASONS) -> pd.DataFrame:
    """Download (if needed) and parse every season into one DataFrame."""
    frames = [parse_gamelog(download_season(s)) for s in seasons]
    games = pd.concat(frames, ignore_index=True)
    # A stable, human-readable key: HOME + date + game number, e.g. BOS202304010.
    # This is the same convention Retrosheet uses for its game IDs.
    games["game_id"] = (
        games["home_team"] + games["date"].dt.strftime("%Y%m%d") + games["game_num"].astype(str)
    )
    return games


if __name__ == "__main__":
    games = load_all()
    download_park_names()
    print(f"Parsed {len(games):,} games across {games['season'].nunique()} seasons")
    print(games.groupby("season")["attendance"].agg(["count", "mean"]).round(0))
