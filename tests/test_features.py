"""Leakage and integrity tests for src/features.py."""
import numpy as np
import pandas as pd

from src import config
from src.clean import clean_games, load_reference
from src.features import build_features, modeling_frame

RECORD_COLS = ["home_wins_pre", "home_losses_pre", "home_win_pct_pre", "home_last10_win_pct",
               "home_gb_pre", "away_wins_pre", "away_win_pct_pre"]


def test_one_row_per_game(features, clean):
    assert len(features) == len(clean)
    assert features["game_id"].is_unique


def test_pregame_wins_match_brute_force(features, clean):
    """wins_pre must equal the number of wins in strictly earlier games."""
    for _, row in features.sample(40, random_state=1).iterrows():
        team, season, n = row["home_team"], row["season"], row["home_team_game"]
        earlier = clean[(clean.season == season) & (
            ((clean.home_team == team) & (clean.home_team_game < n))
            | ((clean.away_team == team) & (clean.away_team_game < n)))]
        wins = (((earlier.home_team == team) & (earlier.home_score > earlier.away_score))
                | ((earlier.away_team == team) & (earlier.away_score > earlier.home_score))).sum()
        assert row["home_wins_pre"] == wins


def test_flipping_a_result_does_not_change_that_games_features(raw_games):
    """The core leakage test: a game's outcome must not affect its own features."""
    teams_ref, _ = load_reference()
    base = build_features(clean_games(raw_games), teams_ref).set_index("game_id")

    flipped = raw_games.copy()
    i = 40  # some mid-season game
    flipped.loc[i, ["home_score", "away_score"]] = (
        flipped.loc[i, "away_score"], flipped.loc[i, "home_score"])
    alt = build_features(clean_games(flipped), teams_ref).set_index("game_id")

    gid = raw_games.loc[i, "game_id"]
    pd.testing.assert_series_equal(base.loc[gid, RECORD_COLS], alt.loc[gid, RECORD_COLS])

    # ...but the home team's *next* game must see the change (otherwise the test is vacuous).
    team, season = raw_games.loc[i, "home_team"], raw_games.loc[i, "season"]
    later = base[(base.season == season) & (base.home_team == team) & (base.date > base.loc[gid, "date"])]
    assert (base.loc[later.index, "home_wins_pre"] != alt.loc[later.index, "home_wins_pre"]).any()


def test_first_game_has_no_record(features):
    first = features[features["home_team_game"] == 1]
    assert (first["home_wins_pre"] == 0).all()
    assert (first["home_losses_pre"] == 0).all()


def test_prev_win_pct_uses_previous_season_only(features, clean):
    s18 = clean[clean.season == 2018]
    w = ((s18.home_team == "BOS") & (s18.home_score > s18.away_score)).sum() + \
        ((s18.away_team == "BOS") & (s18.away_score > s18.home_score)).sum()
    g = ((s18.home_team == "BOS") | (s18.away_team == "BOS")).sum()
    got = features.loc[(features.season == 2019) & (features.home_team == "BOS"), "home_prev_win_pct"]
    assert np.allclose(got, w / g)


def test_division_leader_has_zero_games_back(features):
    assert (features["home_gb_pre"] >= 0).all()
    day_one = features[features["home_team_game"] == 1]
    assert (day_one["home_gb_pre"] == 0).all()


def test_train_and_test_seasons_do_not_overlap():
    assert set(config.TRAIN_SEASONS).isdisjoint(config.TEST_SEASONS)
    assert max(config.TRAIN_SEASONS) < min(config.TEST_SEASONS)
    assert not (set(config.ANALYSIS_SEASONS) & config.COVID_EXCLUDED)


def test_modeling_frame_excludes_neutral_and_missing(features):
    m = modeling_frame(features)
    assert (m["is_neutral_site"] == 0).all()
    assert m["attendance"].notna().all()
