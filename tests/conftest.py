"""Synthetic game logs so tests run in a second, with no download."""
import numpy as np
import pandas as pd
import pytest

from src.clean import clean_games, load_reference
from src.features import build_features

TEAMS = {"BOS": "BOS07", "NYA": "NYC21", "CHN": "CHI11", "SLN": "STL10"}


def make_raw_games(seasons=(2018, 2019), days=30, seed=0) -> pd.DataFrame:
    """A fake schedule in the same shape as src.ingest.load_all() output."""
    rng = np.random.default_rng(seed)
    rows = []
    teams = list(TEAMS)
    for season in seasons:
        game_counts = {t: 0 for t in teams}
        for day in range(days):
            date = pd.Timestamp(season, 4, 1) + pd.Timedelta(days=day)
            order = rng.permutation(teams)
            for home, away in [(order[0], order[1]), (order[2], order[3])]:
                game_counts[home] += 1
                game_counts[away] += 1
                hs, as_ = rng.integers(0, 10, size=2)
                if hs == as_:
                    hs += 1
                rows.append({
                    "date": date, "game_num": 0, "day_of_week": date.strftime("%a"),
                    "away_team": away, "away_league": "", "away_team_game": game_counts[away],
                    "home_team": home, "home_league": "", "home_team_game": game_counts[home],
                    "away_score": int(as_), "home_score": int(hs), "length_outs": 54,
                    "day_night": "N", "park_id": TEAMS[home],
                    "attendance": int(rng.integers(15000, 40000)), "duration_min": 180,
                    "season": season,
                })
    df = pd.DataFrame(rows)
    for col in ["game_num", "away_team_game", "home_team_game", "away_score",
                "home_score", "length_outs", "duration_min", "attendance"]:
        df[col] = df[col].astype("Int64")
    df["game_id"] = df["home_team"] + df["date"].dt.strftime("%Y%m%d") + df["game_num"].astype(str)
    return df


@pytest.fixture
def raw_games():
    return make_raw_games()


@pytest.fixture
def clean(raw_games):
    return clean_games(raw_games)


@pytest.fixture
def features(clean):
    teams_ref, _ = load_reference()
    return build_features(clean, teams_ref)
