"""Shared helpers for every model: the train/test frames and the metrics.

All models predict log(attendance) and are scored on the *attendance* scale
(fans per game), so MAE reads as "off by N fans on a typical game".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.features import load_features, modeling_frame

# Feature families, used to answer "which kind of factor matters most?"
FEATURE_GROUPS = {
    "Home team performance": ["home_win_pct_pre", "home_prev_win_pct", "home_last10_win_pct",
                              "home_gb_pre", "home_in_race_late", "home_out_of_race_late"],
    "Opponent quality / matchup": ["away_win_pct_pre", "away_prev_road_draw", "is_rival", "is_interleague"],
    "Schedule (day, time, month)": ["day_of_week", "is_weekend", "is_night", "month",
                                    "season_progress", "is_home_opener", "is_doubleheader"],
    "Ballpark & market": ["log_capacity", "stadium_age", "new_park", "log_metro_pop", "shared_market",
                          "home_franchise"],
    "Last season's attendance": ["log_prev_avg_att"],
}


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = modeling_frame(load_features())
    m["log_prev_avg_att"] = np.log(m["home_prev_avg_att"])
    m["day_of_week"] = m["day_of_week"].astype(str)
    # Season effects can't be estimated for seasons we haven't seen; models that
    # use them carry the latest training season's level forward (see docs/decisions.md).
    m["season_for_effect"] = m["season"].clip(upper=max(config.TRAIN_SEASONS))
    train, test = m[m.split == "train"].copy(), m[m.split == "test"].copy()
    return train, test


def metrics(y_true_att: np.ndarray, y_pred_att: np.ndarray) -> dict:
    err = np.asarray(y_pred_att) - np.asarray(y_true_att)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / y_true_att)),
    }


# Teams that changed home parks in a test season for reasons unrelated to fans
# (A's to Sacramento, Rays to Steinbrenner Field after hurricane damage).
RELOCATED_TEST = [("ATH", 2025), ("TBA", 2025)]


def relocated_mask(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [(t, s) in RELOCATED_TEST for t, s in zip(df["home_team"], df["season"])], index=df.index)


def score(name: str, test: pd.DataFrame, pred_att: np.ndarray) -> list[dict]:
    """Score on all test games and on test games excluding the two relocations."""
    keep = ~relocated_mask(test).values
    rows = [{"model": name, "test_set": "all 2024-25 games", **metrics(test["attendance"], pred_att)},
            {"model": name, "test_set": "excl. 2025 A's & Rays temp parks",
             **metrics(test["attendance"][keep], np.asarray(pred_att)[keep])}]
    return rows
