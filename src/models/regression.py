"""Phase 4: baselines, linear regression, ridge, and gradient boosting.

Target: log(attendance). Why log? Attendance effects are multiplicative
("Saturday adds ~20%") rather than additive ("Saturday adds 6,000 fans"),
and 20% means very different head counts in Tampa vs Los Angeles. On the log
scale a coefficient b means "about (e^b - 1) x 100% more fans".

Split: train on 2012-2019 + 2022-2023, test on 2024-2025. Never random: a
random split would let the model see July 2024 while predicting June 2024.
Hyperparameters are chosen on a *validation season* (2023) carved out of the
training years, then the model is refit on all training years.

Run:  python -m src.models.regression
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.models import baseline
from src.models.common import FEATURE_GROUPS, load_split, relocated_mask, score
from src.plotting import BLUE, GRAY, ORANGE, TEXT_2, save, setup

VALIDATION_SEASON = 2023

# ---------------------------------------------------------------------------
# 1. OLS with team and season fixed effects (the interpretable model)
# ---------------------------------------------------------------------------
# Win-% style features are multiplied by 10 so a coefficient means "per 10
# percentage points" (e.g. .500 -> .600), a unit people actually talk about.
OLS_TERMS = {
    "Home team performance": ["home_win_pct_10", "home_prev_win_pct_10", "home_last10_win_pct_10",
                              "home_gb_pre", "home_in_race_late", "home_out_of_race_late"],
    "Opponent quality / matchup": ["away_win_pct_10", "away_prev_road_draw_10", "is_rival", "is_interleague"],
    "Schedule (day, time, month)": ["C(day_of_week, Treatment('Wed'))", "is_night", "C(month)",
                                    "is_home_opener", "is_doubleheader"],
    "Ballpark & team identity": ["log_capacity", "new_park", "C(home_franchise)"],
}
ALWAYS = ["C(season_for_effect)"]


def ols_formula(drop_group: str | None = None) -> str:
    terms = [t for g, ts in OLS_TERMS.items() if g != drop_group for t in ts] + ALWAYS
    return "log_attendance ~ " + " + ".join(terms)


OLS_FORMULA = ols_formula()
# Not in OLS: market size, shared market and stadium age are (almost) constant
# within a franchise, so the franchise fixed effect already absorbs them. The
# Bayesian model in Phase 5 explains the team effects *with* those variables.


def add_scaled(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["home_win_pct_pre", "home_prev_win_pct", "home_last10_win_pct", "away_win_pct_pre"]:
        df[c.replace("_pre", "") + "_10" if c.endswith("_pre") else c + "_10"] = df[c] * 10
    df["away_prev_road_draw_10"] = (df["away_prev_road_draw"] - 1) * 10  # per +10% road draw
    return df


def fit_ols(train: pd.DataFrame, formula: str = OLS_FORMULA):
    model = smf.ols(formula, data=add_scaled(train))
    # Games from the same team-season share shocks (a new star, a bad PR month),
    # so errors aren't independent. Clustering the standard errors by team-season
    # keeps the confidence intervals honest.
    groups = pd.factorize(train["home_team"] + train["season"].astype(str))[0]
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def ols_effects(res) -> pd.DataFrame:
    """Coefficients translated to '% change in attendance' with 95% CIs."""
    ci = res.conf_int()
    out = pd.DataFrame({"coef": res.params, "lo": ci[0], "hi": ci[1], "p": res.pvalues})
    out = out[~out.index.str.startswith(("C(home_franchise)", "C(season_for_effect)", "Intercept"))]
    for c in ["coef", "lo", "hi"]:
        out[f"pct_{c}"] = np.expm1(out[c])
    return out.round(4)


# ---------------------------------------------------------------------------
# 2. Ridge and gradient boosting (sklearn)
# ---------------------------------------------------------------------------
NUM = ["home_win_pct_pre", "home_prev_win_pct", "home_last10_win_pct", "home_gb_pre",
       "home_in_race_late", "home_out_of_race_late", "away_win_pct_pre", "away_prev_road_draw",
       "is_rival", "is_interleague", "is_weekend", "is_night", "season_progress", "is_home_opener",
       "is_doubleheader", "log_capacity", "stadium_age", "new_park", "log_metro_pop", "shared_market"]
CAT = ["day_of_week", "month", "home_franchise"]


def ridge_pipeline(alpha: float):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT + ["season_for_effect"]),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))


def gbm_pipeline(params: dict, extra_num: list[str] = ()):
    pre = ColumnTransformer([
        ("num", "passthrough", NUM + list(extra_num)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
    # No season feature: trees can't extrapolate a year they've never seen.
    return make_pipeline(pre, HistGradientBoostingRegressor(random_state=0, **params))


def tune(make, grid: list, train: pd.DataFrame) -> tuple:
    """Pick hyperparameters by fitting on earlier training seasons and scoring the validation season."""
    fit_part = train[train.season < VALIDATION_SEASON]
    val = train[train.season == VALIDATION_SEASON].assign(season_for_effect=VALIDATION_SEASON - 1)
    best = None
    for g in grid:
        m = make(g).fit(fit_part, fit_part["log_attendance"])
        mae = np.mean(np.abs(np.exp(m.predict(val)) - val["attendance"]))
        if best is None or mae < best[1]:
            best = (g, mae)
    return best


def ols_drop_group(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Refit OLS without each feature family and measure how much test MAE rises.

    Unlike permutation importance, this lets the remaining features compensate,
    so it measures what a family adds that nothing else can stand in for.
    """
    def mae(formula):
        res = fit_ols(train, formula)
        return np.mean(np.abs(np.exp(res.predict(add_scaled(test))) - test["attendance"]))
    full = mae(OLS_FORMULA)
    rows = [{"group": g, "mae_increase": mae(ols_formula(g)) - full} for g in OLS_TERMS]
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False)


def grouped_permutation_importance(model, df: pd.DataFrame, groups: dict, n_repeats=5, seed=0) -> pd.DataFrame:
    """How much worse (MAE, in fans) the model gets when a whole feature family is scrambled.

    Shuffling one column at a time understates correlated features (win % and
    last season's win % stand in for each other), so we shuffle each family together.
    """
    rng = np.random.default_rng(seed)
    base = np.mean(np.abs(np.exp(model.predict(df)) - df["attendance"]))
    rows = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in df.columns]
        losses = []
        for _ in range(n_repeats):
            shuffled = df.copy()
            idx = rng.permutation(len(df))
            shuffled[cols] = df[cols].to_numpy()[idx]
            losses.append(np.mean(np.abs(np.exp(model.predict(shuffled)) - df["attendance"])) - base)
        rows.append({"group": name, "mae_increase": np.mean(losses), "sd": np.std(losses)})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_effects(eff: pd.DataFrame):
    labels = {
        "home_win_pct_10": "Home win % this season (+10 pts)",
        "home_prev_win_pct_10": "Home win % last season (+10 pts)",
        "home_last10_win_pct_10": "Home last-10 win % (+10 pts)",
        "home_gb_pre": "Games behind division leader (+1)",
        "home_in_race_late": "In race (≤5 GB), Aug–Sep",
        "home_out_of_race_late": "Out of race (≥15 GB), Aug–Sep",
        "away_win_pct_10": "Opponent win % (+10 pts)",
        "away_prev_road_draw_10": "Opponent road draw (+10%)",
        "is_rival": "Rival / division opponent",
        "is_interleague": "Interleague game",
        "is_night": "Night game",
        "is_home_opener": "Home opener",
        "is_doubleheader": "Doubleheader",
        "new_park": "Park in first 2 seasons",
    }
    dow = {f"C(day_of_week, Treatment('Wed'))[T.{d}]": f"{d} (vs Wed)" for d in ["Mon", "Tue", "Thu", "Fri", "Sat", "Sun"]}
    mon = {f"C(month)[T.{m}]": f"{n} (vs Apr)" for m, n in zip(range(5, 10), ["May", "Jun", "Jul", "Aug", "Sep/Oct"])}
    labels = {**labels, **dow, **mon}
    e = eff.loc[[k for k in labels if k in eff.index]].copy()
    e.index = [labels[k] for k in e.index]
    e = e.sort_values("pct_coef")
    fig, ax = plt.subplots(figsize=(8, 8))
    y = np.arange(len(e))
    ax.hlines(y, e["pct_lo"], e["pct_hi"], color=BLUE, lw=2)
    ax.plot(e["pct_coef"], y, "o", color=BLUE, ms=6)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.set_yticks(y, e.index)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title("OLS effects on attendance (95% CI, team & season fixed effects)")
    ax.set_xlabel("Change in attendance, holding everything else fixed")
    save(fig, config.FIGURES_DIR / "08_ols_effects.png")


def plot_importance(imp: pd.DataFrame, fname: str, title: str):
    imp = imp.sort_values("mae_increase")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(imp["group"], imp["mae_increase"], xerr=imp["sd"], color=BLUE, height=0.6,
            error_kw={"ecolor": TEXT_2, "lw": 1})
    for y, v in enumerate(imp["mae_increase"]):
        ax.text(v + imp["mae_increase"].max() * 0.02, y, f"+{v:,.0f}", va="center", fontsize=9, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Increase in test MAE (fans per game) when the family is scrambled")
    ax.set_title(title)
    save(fig, config.FIGURES_DIR / fname)


def plot_model_comparison(metrics: pd.DataFrame):
    """Bar chart of test MAE. Re-run by src.compare once the Bayesian metrics exist."""
    d = metrics[metrics.test_set == "excl. 2025 A's & Rays temp parks"].sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = [GRAY if m.startswith("Baseline") else BLUE for m in d["model"]]
    ax.barh(d["model"], d["MAE"], color=colors, height=0.6)
    for y, v in enumerate(d["MAE"]):
        ax.text(v + 50, y, f"{v:,.0f}", va="center", fontsize=9, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean absolute error on 2024–25 games (fans per game, lower is better)")
    ax.set_title("Test-set error by model (gray = naive baselines)")
    save(fig, config.FIGURES_DIR / "09_model_comparison.png")


def main():
    setup()
    train, test = load_split()
    rows, preds = [], {}

    preds["Baseline: team historical avg"] = baseline.team_average(train, test)
    preds["Baseline: last season avg"] = baseline.last_season_average(train, test)

    ols = fit_ols(train)
    preds["OLS (team + season FE)"] = np.exp(ols.predict(add_scaled(test)))
    eff = ols_effects(ols)
    eff.to_csv(config.RESULTS_DIR / "ols_effects.csv")
    (config.RESULTS_DIR / "ols_summary.txt").write_text(ols.summary().as_text())

    alpha, _ = tune(ridge_pipeline, [0.1, 1, 10, 100, 1000], train)
    ridge = ridge_pipeline(alpha).fit(train, train["log_attendance"])
    preds[f"Ridge (alpha={alpha})"] = np.exp(ridge.predict(test))

    grid = [{"max_iter": n, "learning_rate": lr, "max_leaf_nodes": 31, "min_samples_leaf": 40}
            for n in (300, 600) for lr in (0.05, 0.1)]
    gparams, _ = tune(gbm_pipeline, grid, train)
    gbm = gbm_pipeline(gparams).fit(train, train["log_attendance"])
    preds["Gradient boosting"] = np.exp(gbm.predict(test))

    gbm_lag = gbm_pipeline(gparams, ["log_prev_avg_att"]).fit(train, train["log_attendance"])
    preds["Gradient boosting + last season att."] = np.exp(gbm_lag.predict(test))

    for name, p in preds.items():
        rows += score(name, test, p)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(config.RESULTS_DIR / "model_metrics.csv", index=False)

    keep = test[~relocated_mask(test)]
    imp = grouped_permutation_importance(gbm, keep, {k: v for k, v in FEATURE_GROUPS.items()
                                                     if k != "Last season's attendance"})
    imp.to_csv(config.RESULTS_DIR / "gbm_group_importance.csv", index=False)
    drop = ols_drop_group(train, keep)
    drop.to_csv(config.RESULTS_DIR / "ols_drop_group.csv", index=False)

    plot_effects(eff)
    plot_importance(imp, "10_feature_importance.png", "What drives the gradient-boosting model's predictions?")
    plot_model_comparison(metrics)

    test_out = test[["game_id", "season", "home_team", "attendance"]].copy()
    for name, p in preds.items():
        test_out[name] = np.round(p)
    test_out.to_csv(config.PROCESSED_DIR / "test_predictions.csv", index=False)
    (config.RESULTS_DIR / "regression_settings.json").write_text(json.dumps(
        {"ridge_alpha": alpha, "gbm_params": gparams, "ols_r2_train": ols.rsquared,
         "n_train": len(train), "n_test": len(test)}, indent=2))

    print(metrics.round(3).to_string(index=False))
    print("\nOLS effects:\n", eff[["pct_coef", "pct_lo", "pct_hi", "p"]].to_string())
    print("\nGBM grouped importance:\n", imp.round(0).to_string(index=False))
    print("\nOLS drop-one-family (test MAE increase):\n", drop.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
