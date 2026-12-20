"""Naive baselines. Every fancier model has to beat these to be worth anything.

1. Team historical average: each franchise's mean attendance over all training games.
2. Last season's average: the home franchise's mean attendance in its previous
   normal season (2023 for 2024, 2024 for 2025). Hard to beat, because it already
   reflects market, ballpark, and recent team quality.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def team_average(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    means = train.groupby("home_franchise")["attendance"].mean()
    return test["home_franchise"].map(means).fillna(train["attendance"].mean()).to_numpy()


def last_season_average(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return test["home_prev_avg_att"].fillna(train["attendance"].mean()).to_numpy()
