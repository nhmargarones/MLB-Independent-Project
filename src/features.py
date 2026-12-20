"""Phase 2b: feature engineering, with one rule above all others:

    A feature for a game may only use information available *before first pitch*.

Breaking that rule ("leakage") makes a model look great in testing and useless
in practice. Example: using a team's *final* season win % to predict an April
game sneaks in the future. So every record-based feature is computed from games
strictly earlier in the season, and every "last season" feature uses season - 1.

tests/test_features.py checks this mechanically.

Run:  python -m src.features
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Shrinkage strength for early-season win %: how many "pseudo-games" of last
# season's record we blend in. With K = 20, after 20 games the current season
# and last season get equal weight. See docs/decisions.md (this is a Beta prior).
SHRINK_K = 20
LEAGUE_AVG_WIN_PCT = 0.5

# Historic / geographic rivalries beyond same-division matchups.
RIVAL_PAIRS = {
    frozenset(p) for p in [
        ("NYY", "NYM"), ("CHC", "CWS"), ("LAD", "LAA"), ("SF", "ATH"),
        ("NYY", "BOS"), ("LAD", "SF"), ("CHC", "STL"), ("TEX", "HOU"),
        ("BAL", "WSH"), ("KC", "STL"), ("MIA", "TB"), ("CIN", "CLE"),
    ]
}

DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------------------------------------------------------------------------
# Team-level records
# ---------------------------------------------------------------------------
def team_game_log(games: pd.DataFrame) -> pd.DataFrame:
    """Stack each game twice (home view + away view) -> one row per team-game."""
    common = ["game_id", "season", "date", "game_num"]
    home = games[common + ["home_team", "home_franchise", "home_team_game", "home_score", "away_score"]].rename(
        columns={"home_team": "team", "home_franchise": "franchise", "home_team_game": "team_game",
                 "home_score": "rs", "away_score": "ra"})
    away = games[common + ["away_team", "away_franchise", "away_team_game", "away_score", "home_score"]].rename(
        columns={"away_team": "team", "away_franchise": "franchise", "away_team_game": "team_game",
                 "away_score": "rs", "home_score": "ra"})
    log = pd.concat([home, away], ignore_index=True)
    log["win"] = (log["rs"] > log["ra"]).astype(float)
    log["decided"] = (log["rs"] != log["ra"]).astype(float)  # ties/suspended don't count
    return log.sort_values(["team", "season", "date", "game_num", "team_game"]).reset_index(drop=True)


def pregame_records(log: pd.DataFrame) -> pd.DataFrame:
    """Wins/losses *before* each game. The .shift(1) is what prevents leakage:
    a game's own result is never included in its own features."""
    g = log.groupby(["team", "season"], sort=False)
    log = log.copy()
    log["wins_pre"] = g["win"].transform(lambda s: s.shift(1, fill_value=0).cumsum())
    log["decided_pre"] = g["decided"].transform(lambda s: s.shift(1, fill_value=0).cumsum())
    log["losses_pre"] = log["decided_pre"] - log["wins_pre"]
    # Recent form: win % over the previous 10 decided games (NaN until 1 game played).
    log["last10_win_pct"] = g["win"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    return log


def season_summary(log: pd.DataFrame) -> pd.DataFrame:
    """End-of-season win % per franchise (only used as *last season's* record)."""
    s = log.groupby(["franchise", "season"]).agg(wins=("win", "sum"), decided=("decided", "sum")).reset_index()
    s["win_pct"] = s["wins"] / s["decided"]
    return s[["franchise", "season", "win_pct"]]


def division_games_back(games: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """Games behind the division leader at the *start* of each date."""
    div = pd.concat([
        games[["season", "home_team", "home_division"]].set_axis(["season", "team", "division"], axis=1),
        games[["season", "away_team", "away_division"]].set_axis(["season", "team", "division"], axis=1),
    ]).drop_duplicates(["season", "team"])
    # End-of-day cumulative record for each team, then shift to "start of next game day".
    daily = log.groupby(["team", "season", "date"]).agg(w=("win", "sum"), d=("decided", "sum")).reset_index()
    daily["W"] = daily.groupby(["team", "season"])["w"].cumsum()
    daily["L"] = daily.groupby(["team", "season"])["d"].cumsum() - daily["W"]

    out = []
    for season, sdf in daily.groupby("season"):
        dates = np.sort(sdf["date"].unique())
        teams = sdf["team"].unique()
        grid = pd.MultiIndex.from_product([teams, dates], names=["team", "date"])
        # Record at END of each date, forward-filled; shifting by one date gives start-of-day.
        end = sdf.set_index(["team", "date"])[["W", "L"]].reindex(grid)
        end = end.groupby(level="team").ffill().fillna(0)
        start = end.groupby(level="team").shift(1).fillna(0).reset_index()
        start["season"] = season
        start = start.merge(div, on=["season", "team"], how="left")
        lead = start.assign(diff=start["W"] - start["L"]).groupby(["date", "division"])["diff"].transform("max")
        start["gb_pre"] = (lead - (start["W"] - start["L"])) / 2
        out.append(start[["team", "season", "date", "gb_pre"]])
    return pd.concat(out, ignore_index=True)


def road_draw_index(games: pd.DataFrame) -> pd.DataFrame:
    """How much a visiting franchise lifts the crowd vs. the home team's season average.

    Proxy for "star power": 1.10 means crowds were 10% above normal when they visited.
    Computed per season; features use the *previous* season's value.
    """
    g = games[(~games["is_neutral_site"]) & games["attendance"].notna()].copy()
    g["home_avg"] = g.groupby(["home_team", "season"])["attendance"].transform("mean")
    g["ratio"] = g["attendance"] / g["home_avg"]
    return (g.groupby(["away_franchise", "season"])["ratio"].mean()
            .rename("road_draw").reset_index().rename(columns={"away_franchise": "franchise"}))


def previous_season(season: int) -> int:
    """Last season with normal crowds, for attendance-based lags (2022 -> 2019)."""
    prev = season - 1
    while prev in config.COVID_EXCLUDED:
        prev -= 1
    return prev


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def build_features(games: pd.DataFrame, teams_ref: pd.DataFrame) -> pd.DataFrame:
    """games = output of src.clean.clean_games. Returns one row per game."""
    log = pregame_records(team_game_log(games))
    summary = season_summary(log)
    gb = division_games_back(games, log)
    draw = road_draw_index(games)

    df = games.copy()

    # --- Pre-game records for home and away teams -------------------------
    rec_cols = ["game_id", "team", "wins_pre", "losses_pre", "decided_pre", "last10_win_pct"]
    for side in ("home", "away"):
        rec = log[rec_cols].rename(columns={c: f"{side}_{c}" for c in rec_cols if c != "game_id"})
        df = df.merge(rec, left_on=["game_id", f"{side}_team"], right_on=["game_id", f"{side}_team"], how="left")

        # Last season's win % (by franchise, so FLO->MIA and OAK->ATH carry over).
        prev = summary.rename(columns={"franchise": f"{side}_franchise", "win_pct": f"{side}_prev_win_pct"})
        prev = prev.assign(season=prev["season"] + 1)
        df = df.merge(prev, on=[f"{side}_franchise", "season"], how="left")
        df[f"{side}_prev_win_pct"] = df[f"{side}_prev_win_pct"].fillna(LEAGUE_AVG_WIN_PCT)

        # Shrunk current win %: (W + K * last_season) / (G + K).
        df[f"{side}_win_pct_pre"] = (
            (df[f"{side}_wins_pre"] + SHRINK_K * df[f"{side}_prev_win_pct"])
            / (df[f"{side}_decided_pre"] + SHRINK_K)
        )
        df[f"{side}_last10_win_pct"] = df[f"{side}_last10_win_pct"].fillna(df[f"{side}_prev_win_pct"])

        df = df.merge(gb.rename(columns={"team": f"{side}_team", "gb_pre": f"{side}_gb_pre"}),
                      on=[f"{side}_team", "season", "date"], how="left")

    # --- Opponent star power: last season's road draw ---------------------
    df["prev_season_for_att"] = df["season"].map(previous_season)
    d = draw.rename(columns={"franchise": "away_franchise", "season": "prev_season_for_att",
                             "road_draw": "away_prev_road_draw"})
    df = df.merge(d, on=["away_franchise", "prev_season_for_att"], how="left")
    df["away_prev_road_draw"] = df["away_prev_road_draw"].fillna(1.0)

    # --- Home team's previous-season attendance (a strong, legitimate prior) --
    home_avg = (games[(~games["is_neutral_site"])]
                .groupby(["home_franchise", "season"])["attendance"].mean()
                .rename("home_prev_avg_att").reset_index()
                .rename(columns={"season": "prev_season_for_att"}))
    df = df.merge(home_avg, on=["home_franchise", "prev_season_for_att"], how="left")

    # --- Calendar & game context ------------------------------------------
    df["month"] = df["date"].dt.month.clip(lower=4, upper=9)  # fold March into April, Oct into Sept
    df["day_of_week"] = pd.Categorical(df["day_of_week"], categories=DOW_ORDER)
    df["is_weekend"] = df["day_of_week"].isin(["Fri", "Sat", "Sun"])
    df["is_night"] = df["day_night"].eq("N")
    df["season_progress"] = df["home_team_game"] / 162

    home_games = df[~df["is_neutral_site"]].sort_values(["date", "game_num"])
    opener_ids = home_games.groupby(["home_team", "season"])["game_id"].first()
    df["is_home_opener"] = df["game_id"].isin(opener_ids)

    # --- Matchup -----------------------------------------------------------
    df["same_division"] = df["home_division"] == df["away_division"]
    df["is_interleague"] = df["home_division"].str[:2] != df["away_division"].str[:2]
    pairs = [frozenset((h, a)) for h, a in zip(df["home_franchise"], df["away_franchise"])]
    df["is_rival"] = df["same_division"] | pd.Series([p in RIVAL_PAIRS for p in pairs], index=df.index)

    # --- Playoff race (pre-game standings) ---------------------------------
    late = df["date"].dt.month >= 8
    df["home_in_race_late"] = late & (df["home_gb_pre"] <= 5)
    df["home_out_of_race_late"] = late & (df["home_gb_pre"] >= 15)

    # --- Ballpark & market --------------------------------------------------
    mkt = teams_ref.set_index("team_id")
    df["metro_pop_millions"] = df["home_team"].map(mkt["metro_pop_millions"])
    df["shared_market"] = df["home_team"].map(mkt["shared_market"]).astype(bool)
    df["log_metro_pop"] = np.log(df["metro_pop_millions"])
    df["stadium_age"] = df["season"] - df["opened"]
    df["new_park"] = df["stadium_age"].between(0, 1)  # "honeymoon" years
    df["log_capacity"] = np.log(df["capacity"])

    # --- Targets -------------------------------------------------------------
    df["log_attendance"] = np.log(df["attendance"])

    bool_cols = df.select_dtypes(bool).columns
    df[bool_cols] = df[bool_cols].astype(int)
    assert df["game_id"].is_unique, "feature merge created duplicate games"
    return df


# Columns used by the models (kept here so every model uses the same list).
NUMERIC_FEATURES = [
    "home_win_pct_pre", "home_prev_win_pct", "home_last10_win_pct", "home_gb_pre",
    "away_win_pct_pre", "away_prev_road_draw",
    "is_weekend", "is_night", "is_home_opener", "is_doubleheader",
    "is_rival", "is_interleague", "home_in_race_late", "home_out_of_race_late",
    "season_progress", "log_capacity", "stadium_age", "new_park",
    "log_metro_pop", "shared_market",
]
CATEGORICAL_FEATURES = ["day_of_week", "month"]


def modeling_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for modeling: analysis seasons, home park, attendance known."""
    m = features[
        features["season"].isin(config.ANALYSIS_SEASONS)
        & (features["is_neutral_site"] == 0)
        & features["attendance"].notna()
        & features["capacity"].notna()
    ].copy()
    m["split"] = np.where(m["season"].isin(config.TEST_SEASONS), "test", "train")
    return m


def load_features(rebuild: bool = False) -> pd.DataFrame:
    """Build features from the raw logs (cached to data/processed/features.pkl)."""
    cache = config.PROCESSED_DIR / "features.pkl"
    if cache.exists() and not rebuild:
        return pd.read_pickle(cache)
    from src.clean import clean_games, load_reference
    from src.ingest import load_all
    teams_ref, _ = load_reference()
    feats = build_features(clean_games(load_all()), teams_ref)
    feats.to_pickle(cache)
    return feats


if __name__ == "__main__":
    from src.db import get_engine
    feats = load_features(rebuild=True)
    m = modeling_frame(feats)
    keep = ["game_id", "season"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [
        "attendance", "log_attendance", "pct_capacity", "home_prev_avg_att"]
    out = m[keep].copy()
    out["day_of_week"] = out["day_of_week"].astype(str)
    out.to_sql("game_features", get_engine(), if_exists="replace", index=False)
    print(f"{len(m):,} modeling rows ({(m.split == 'train').sum():,} train / {(m.split == 'test').sum():,} test)")
    print(m[NUMERIC_FEATURES].describe().T.round(3).to_string())
