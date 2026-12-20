"""Phase 5: hierarchical Bayesian model of log attendance (PyMC).

Model (i = game, t = home franchise, s = season):

    y_i      ~ StudentT(nu, mu_i, sigma)                      likelihood
    mu_i     = alpha_t + season_s + eta_ts + (beta_win + u_t) * win_i + X_i @ beta
    eta_ts   ~ Normal(0, tau_ts)                              team-season shock
    alpha_t  ~ Normal(gamma_0 + gamma_mkt * log_metro_t + gamma_shared * shared_t, tau_alpha)
    u_t      ~ Normal(0, tau_win)                             team-specific win sensitivity
    season_s ~ ZeroSumNormal(0.15)

Why each piece (more in docs/bayesian_model.md):
* Partial pooling: alpha_t is pulled toward what its market size predicts, more
  strongly for teams with less/noisier data. Same for u_t: we can ask "do some
  fan bases respond to winning more?" without 30 separate noisy regressions.
* Group-level predictors: unlike the OLS fixed effects, we can *explain* the
  team effects with market size instead of just absorbing them.
* Team-season effects eta_ts: games from the same team-season share shocks
  (a star signing, a new marketing push). Without this term the model would
  treat 81 home games as 81 independent pieces of evidence about last
  season's win % (which is constant within a season) and report credible
  intervals that are far too narrow. This is the Bayesian analogue of the
  clustered standard errors in the OLS model.
* Student-t: rainouts, weather and data errors produce fat lower tails. A
  Student-t lets those games be outliers instead of dragging the fit.
* Censoring (option --censored): a sellout says "demand >= capacity", not
  "demand = capacity". With --censored, games at >= 98% of listed capacity are
  treated as right-censored at that level.

Run:  python -m src.models.bayesian            (about 5-15 minutes on a laptop)
      python -m src.models.bayesian --censored
"""
from __future__ import annotations

import argparse
import json

import arviz as az
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import pymc as pm

from src import config
from src.models.common import load_split, score
from src.plotting import BLUE, GRAY, ORANGE, TEXT_2, save, setup

DOWS = ["Mon", "Tue", "Thu", "Fri", "Sat", "Sun"]  # Wednesday is the baseline
MONTHS = [5, 6, 7, 8, 9]                           # April is the baseline
GAME_FEATURES = [
    "home_prev_win_10", "home_last10_10", "home_gb_pre_5", "home_in_race_late", "home_out_of_race_late",
    "away_win_10", "away_road_draw_10", "is_rival", "is_interleague",
    "is_night", "is_home_opener", "is_doubleheader", "new_park", "log_capacity_c", "stadium_age_10",
] + [f"dow_{d}" for d in DOWS] + [f"month_{m}" for m in MONTHS]


def draws_of(idata, name: str, group: str = "posterior") -> np.ndarray:
    """All posterior draws of a variable, chains stacked: shape (n_draws, *dims)."""
    v = np.asarray(idata[group][name].values)
    return v.reshape(-1, *v.shape[2:])


def hdi(x: np.ndarray, prob: float = 0.95) -> tuple[float, float]:
    """Highest-density interval: the narrowest interval holding `prob` of the draws."""
    x = np.sort(np.asarray(x).ravel())
    n = int(np.floor(prob * len(x)))
    widths = x[n:] - x[: len(x) - n]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + n])


def design(df: pd.DataFrame, centers: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Build the predictor matrix. Centering uses *training* means only (no leakage)."""
    X = pd.DataFrame(index=df.index)
    if centers is None:
        centers = {"win": df["home_win_pct_pre"].mean(), "prev": df["home_prev_win_pct"].mean(),
                   "last10": df["home_last10_win_pct"].mean(), "away": df["away_win_pct_pre"].mean(),
                   "cap": df["log_capacity"].mean(), "age": df["stadium_age"].mean(),
                   "gb": df["home_gb_pre"].mean()}
    X["home_win_10"] = (df["home_win_pct_pre"] - centers["win"]) * 10
    X["home_prev_win_10"] = (df["home_prev_win_pct"] - centers["prev"]) * 10
    X["home_last10_10"] = (df["home_last10_win_pct"] - centers["last10"]) * 10
    X["home_gb_pre_5"] = (df["home_gb_pre"] - centers["gb"]) / 5
    X["away_win_10"] = (df["away_win_pct_pre"] - centers["away"]) * 10
    X["away_road_draw_10"] = (df["away_prev_road_draw"] - 1) * 10
    X["log_capacity_c"] = df["log_capacity"] - centers["cap"]
    X["stadium_age_10"] = (df["stadium_age"] - centers["age"]) / 10
    for c in ["home_in_race_late", "home_out_of_race_late", "is_rival", "is_interleague", "is_night",
              "is_home_opener", "is_doubleheader", "new_park"]:
        X[c] = df[c].astype(float)
    for d in DOWS:
        X[f"dow_{d}"] = (df["day_of_week"] == d).astype(float)
    for m in MONTHS:
        X[f"month_{m}"] = (df["month"] == m).astype(float)
    return X, centers


def team_table(train: pd.DataFrame) -> pd.DataFrame:
    """Team-level predictors (one row per franchise) for the group-level regression."""
    t = train.groupby("home_franchise").agg(log_metro=("log_metro_pop", "mean"),
                                            shared=("shared_market", "mean")).reset_index()
    t["log_metro_std"] = (t["log_metro"] - t["log_metro"].mean()) / t["log_metro"].std()
    t["shared"] = t["shared"].round()
    return t


def build_model(train: pd.DataFrame, censored: bool = False) -> tuple[pm.Model, dict]:
    X, centers = design(train)
    teams = team_table(train)
    team_idx = pd.Categorical(train["home_franchise"], categories=teams["home_franchise"]).codes
    seasons = [int(s) for s in sorted(train["season"].unique())]
    season_idx = pd.Categorical(train["season"], categories=seasons).codes
    ts_idx, ts_labels = pd.factorize(train["home_franchise"] + "_" + train["season"].astype(str))
    y = train["log_attendance"].to_numpy()
    coords = {"team": teams["home_franchise"].tolist(), "season": seasons,
              "feature": GAME_FEATURES,
              "team_season": [str(x) for x in ts_labels], "obs": list(range(len(train)))}

    with pm.Model(coords=coords) as model:
        # ---- Team level -----------------------------------------------------
        # exp(10.2) ~ 27k fans: a sensible center for an average team.
        gamma_0 = pm.Normal("gamma_0", 10.2, 0.5)
        gamma_mkt = pm.Normal("gamma_mkt", 0, 0.3)       # +1 SD market size -> e^0.3 = +35% is a generous prior range
        gamma_shared = pm.Normal("gamma_shared", 0, 0.3)
        tau_alpha = pm.HalfNormal("tau_alpha", 0.5)
        # Centered parameterization. With ~800 games per team the data pin down
        # each team's effect, and the centered form samples much better than the
        # "non-centered" trick that helps when groups have little data.
        alpha = pm.Normal("alpha", gamma_0 + gamma_mkt * teams["log_metro_std"].values
                          + gamma_shared * teams["shared"].values, tau_alpha, dims="team")

        beta_win = pm.Normal("beta_win", 0, 0.2)          # per +10 pts of win %
        tau_win = pm.HalfNormal("tau_win", 0.1)
        team_win = pm.Normal("team_win", beta_win, tau_win, dims="team")

        season_eff = pm.ZeroSumNormal("season_eff", sigma=0.15, dims="season")

        tau_ts = pm.HalfNormal("tau_ts", 0.2)
        z_ts = pm.Normal("z_ts", 0, 1, dims="team_season")  # non-centered: only ~80 games each
        eta_ts = pm.Deterministic("eta_ts", tau_ts * z_ts, dims="team_season")

        # ---- Game level ------------------------------------------------------
        # Normal(0, 0.2): most game-level effects should be within +-40%.
        # The home opener is the exception, but 0.2 is a prior SD, not a cap.
        beta = pm.Normal("beta", 0, 0.2, dims="feature")

        mu = (alpha[team_idx] + season_eff[season_idx] + eta_ts[ts_idx]
              + team_win[team_idx] * X["home_win_10"].values
              + pm.math.dot(X[GAME_FEATURES].values, beta))

        sigma = pm.HalfNormal("sigma", 0.5)
        nu = pm.Gamma("nu", 2, 0.1)  # mean 20; small values = heavy tails
        if censored:
            upper = np.log(0.98 * train["capacity"].to_numpy())
            pm.Censored("y", pm.StudentT.dist(nu=nu, mu=mu, sigma=sigma),
                        lower=None, upper=upper, observed=np.minimum(y, upper), dims="obs")
        else:
            pm.StudentT("y", nu=nu, mu=mu, sigma=sigma, observed=y, dims="obs")

    meta = {"centers": centers, "teams": teams, "seasons": seasons}
    return model, meta


def predict_log_mu(idata, meta: dict, df: pd.DataFrame) -> np.ndarray:
    """Posterior draws of mu for new games (draws x games).

    Unseen seasons use the latest training season's effect (same rule as the OLS model).
    The team-season shock of a *new* season is unknown, so its mean is 0; its
    spread (tau_ts) is added when simulating predictive intervals.
    """
    X, _ = design(df, meta["centers"])
    t_idx = pd.Categorical(df["home_franchise"], categories=meta["teams"]["home_franchise"]).codes
    s_idx = pd.Categorical(df["season"].clip(upper=max(meta["seasons"])), categories=meta["seasons"]).codes
    alpha = draws_of(idata, "alpha")        # draws x team
    team_win = draws_of(idata, "team_win")
    season = draws_of(idata, "season_eff")
    beta = draws_of(idata, "beta")          # draws x feature
    return (alpha[:, t_idx] + season[:, s_idx] + team_win[:, t_idx] * X["home_win_10"].values
            + beta @ X[GAME_FEATURES].values.T)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_prior_predictive(prior, y_obs, suffix):
    sims = np.exp(draws_of(prior, "y", "prior_predictive"))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 80000, 81)
    for k in range(min(30, sims.shape[0])):
        ax.hist(np.clip(sims[k], 0, 80000), bins=bins, histtype="step", color=GRAY, alpha=0.4, density=True)
    ax.hist(np.exp(y_obs), bins=bins, histtype="step", color=BLUE, lw=2, density=True, label="Observed")
    ax.plot([], [], color=GRAY, label="Simulated from priors")
    ax.legend()
    ax.set_yticks([])
    ax.set_xlabel("Attendance per game")
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    share = float((sims > 60000).mean())
    ax.set_title(f"Prior predictive check: priors are loose ({share:.0%} of simulated games > 60k fans)")
    save(fig, config.FIGURES_DIR / f"11_prior_predictive{suffix}.png")


def plot_posterior_predictive(idata, y_obs, suffix):
    allsims = draws_of(idata, "y", "posterior_predictive")
    pick = np.random.default_rng(0).choice(len(allsims), 30, replace=False)
    sims = np.exp(allsims[pick])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 65000, 66)
    for s in sims:
        ax.hist(np.clip(s, 0, 65000), bins=bins, histtype="step", color=GRAY, alpha=0.4, density=True)
    ax.hist(np.exp(y_obs), bins=bins, histtype="step", color=BLUE, lw=2, density=True, label="Observed")
    ax.plot([], [], color=GRAY, label="Replicated from posterior")
    ax.legend()
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Attendance per game (training seasons)")
    ax.set_title("Posterior predictive check: the model misses the pile-up just below capacity")
    save(fig, config.FIGURES_DIR / f"12_posterior_predictive{suffix}.png")


def plot_team_win_sensitivity(idata, suffix):
    tw = draws_of(idata, "team_win")
    teams = [str(t) for t in idata["posterior"]["team"].values]
    ints = np.array([hdi(tw[:, j]) for j in range(tw.shape[1])])
    d = pd.DataFrame({"mean": np.expm1(tw.mean(0)), "lo": np.expm1(ints[:, 0]), "hi": np.expm1(ints[:, 1])},
                     index=teams).sort_values("mean")
    overall = float(np.expm1(draws_of(idata, "beta_win").mean()))
    fig, ax = plt.subplots(figsize=(7, 8))
    y = np.arange(len(d))
    ax.hlines(y, d["lo"], d["hi"], color=BLUE, lw=2)
    ax.plot(d["mean"], y, "o", color=BLUE, ms=5)
    ax.axvline(overall, color=ORANGE, lw=1.5)
    ax.text(overall, len(d) - 0.3, f" league avg {overall:+.1%}", color=ORANGE, va="bottom")
    ax.set_yticks(y, d.index)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Attendance change per +10 pts of current win % (95% credible interval)")
    ax.set_title("Which fan bases respond most to winning? (partially pooled)")
    save(fig, config.FIGURES_DIR / f"13_team_win_sensitivity{suffix}.png")


def effects_table(idata) -> pd.DataFrame:
    rows = []
    def add(name, draws):
        draws = np.asarray(draws).ravel()
        lo, hi = hdi(draws)
        rows.append({"effect": name, "mean": np.expm1(draws.mean()), "lo95": np.expm1(lo), "hi95": np.expm1(hi),
                     "p_positive": float((draws > 0).mean())})
    add("home win % this season (+10 pts), league avg", draws_of(idata, "beta_win"))
    beta = draws_of(idata, "beta")
    for j, f in enumerate(GAME_FEATURES):
        add(f, beta[:, j])
    add("market size (+1 SD log metro pop)", draws_of(idata, "gamma_mkt"))
    add("shared market (2-team city)", draws_of(idata, "gamma_shared"))
    add("team-to-team SD of baseline (tau_alpha)", draws_of(idata, "tau_alpha"))
    add("team-to-team SD of win sensitivity (tau_win)", draws_of(idata, "tau_win"))
    add("team-season shock SD (tau_ts)", draws_of(idata, "tau_ts"))
    return pd.DataFrame(rows).round(4)


def main(censored: bool = False, draws: int = 1000, tune: int = 1000, chains: int = 4):
    setup()
    suffix = "_censored" if censored else ""
    train, test = load_split()
    model, meta = build_model(train, censored=censored)

    with model:
        prior = pm.sample_prior_predictive(200, random_seed=1)
        # nutpie (a Rust NUTS implementation) is several times faster than PyMC's
        # default sampler here; fall back to the default if it isn't installed.
        try:
            import nutpie  # noqa: F401
            sampler = {"nuts_sampler": "nutpie"}
        except ImportError:
            sampler = {"cores": chains}
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=0.9,
                          random_seed=42, progressbar=False, **sampler)
        if not censored:
            pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=2, progressbar=False)
    try:  # needs h5netcdf or netCDF4; the saved trace is handy for notebooks but optional
        idata.to_netcdf(config.PROCESSED_DIR / f"bayes_idata{suffix}.nc")
    except (ValueError, ImportError) as e:
        print(f"(skipping trace save: {e})")

    # --- Convergence diagnostics -------------------------------------------
    summ = az.summary(idata, var_names=["gamma_0", "gamma_mkt", "gamma_shared", "tau_alpha", "beta_win",
                                        "tau_win", "tau_ts", "beta", "alpha", "team_win", "season_eff", "sigma", "nu"])
    summ.to_csv(config.RESULTS_DIR / f"bayes_summary{suffix}.csv")
    diag = {
        "max_r_hat": float(summ["r_hat"].max()),
        "min_ess_bulk": float(summ["ess_bulk"].min()),
        "min_ess_tail": float(summ["ess_tail"].min()),
        "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
        "draws": draws, "chains": chains, "censored": censored,
        "n_censored": int((train["log_attendance"] >= np.log(0.98 * train["capacity"])).sum()) if censored else 0,
    }

    # --- Effects with credible intervals -----------------------------------
    eff = effects_table(idata)
    eff.to_csv(config.RESULTS_DIR / f"bayes_effects{suffix}.csv", index=False)

    # --- Out-of-sample accuracy (same test set as Phase 4) -----------------
    mu = predict_log_mu(idata, meta, test)
    pred = np.exp(np.median(mu, axis=0))
    rows = score("Bayesian hierarchical" + (" (censored)" if censored else ""), test, pred)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / f"bayes_metrics{suffix}.csv", index=False)
    # Coverage: how often does the 90% predictive interval contain the real crowd?
    nu, sigma, tau_ts = draws_of(idata, "nu"), draws_of(idata, "sigma"), draws_of(idata, "tau_ts")
    rng = np.random.default_rng(0)
    k = rng.choice(mu.shape[0], min(400, mu.shape[0]), replace=False)
    ts_codes = pd.factorize(test["home_franchise"] + "_" + test["season"].astype(str))[0]
    new_shock = rng.normal(0, 1, size=(len(k), ts_codes.max() + 1)) * tau_ts[k, None]
    sims = (mu[k] + new_shock[:, ts_codes]
            + sigma[k, None] * rng.standard_t(nu[k, None], size=(len(k), mu.shape[1])))
    lo, hi = np.percentile(np.exp(sims), [5, 95], axis=0)
    diag["test_90pct_interval_coverage"] = float(np.mean((test["attendance"] >= lo) & (test["attendance"] <= hi)))
    (config.RESULTS_DIR / f"bayes_diagnostics{suffix}.json").write_text(json.dumps(diag, indent=2))

    plot_prior_predictive(prior, train["log_attendance"].to_numpy(), suffix)
    if not censored:
        plot_posterior_predictive(idata, train["log_attendance"].to_numpy(), suffix)
    plot_team_win_sensitivity(idata, suffix)

    print(json.dumps(diag, indent=2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(eff.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--censored", action="store_true")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--prior-only", action="store_true", help="only redraw the prior predictive figure")
    a = ap.parse_args()
    if a.prior_only:
        setup()
        tr, _ = load_split()
        with build_model(tr)[0]:
            plot_prior_predictive(pm.sample_prior_predictive(200, random_seed=1),
                                  tr["log_attendance"].to_numpy(), "")
    else:
        main(a.censored, a.draws, a.tune, a.chains)
