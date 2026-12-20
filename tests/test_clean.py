import numpy as np

from src.clean import clean_games


def test_zero_attendance_becomes_missing(raw_games):
    raw_games.loc[0, "attendance"] = 0
    out = clean_games(raw_games)
    gid = raw_games.loc[0, "game_id"]
    assert np.isnan(out.loc[out.game_id == gid, "attendance"].iloc[0])


def test_neutral_site_flagged(raw_games):
    raw_games.loc[5, "park_id"] = "LON01"  # a London Series game
    out = clean_games(raw_games)
    gid = raw_games.loc[5, "game_id"]
    assert out.loc[out.game_id == gid, "is_neutral_site"].iloc[0]
    assert out["is_neutral_site"].sum() == 1


def test_no_duplicate_games(clean):
    assert clean["game_id"].is_unique


def test_capacity_attached_for_home_parks(clean):
    assert clean.loc[~clean.is_neutral_site, "capacity"].notna().all()


def test_franchise_links_relocated_codes():
    from src.clean import load_reference
    teams, _ = load_reference()
    fran = teams.set_index("team_id")["franchise_id"]
    assert fran["OAK"] == fran["ATH"]
    assert fran["FLO"] == fran["MIA"]
