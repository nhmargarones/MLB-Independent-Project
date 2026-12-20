"""Phase 3: exploratory data analysis. Produces the figures in reports/figures
and a small table of numbers quoted in docs/findings.md.

Run:  python -m src.eda
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src import config
from src.features import DOW_ORDER, load_features, modeling_frame
from src.plotting import AQUA, BLUE, GRAY, ORANGE, TEXT_2, save, setup

FIG = config.FIGURES_DIR


def season_trend(feats: pd.DataFrame) -> dict:
    g = feats[(feats.is_neutral_site == 0) & (feats.season >= 2012)]
    by = g.groupby("season")["attendance"].mean().reindex(range(2012, config.LAST_SEASON + 1))
    fig, ax = plt.subplots(figsize=(8, 4))
    normal = by.copy()
    normal[list(config.COVID_EXCLUDED)] = np.nan
    ax.plot(by.index, normal.values, color=BLUE, marker="o", ms=5)
    ax.plot([2021], [by[2021]], marker="o", ms=7, color=ORANGE, ls="none")
    ax.annotate("2021: capacity limits", (2021, by[2021]), xytext=(8, 0), textcoords="offset points",
                va="center", color=TEXT_2)
    ax.axvspan(2019.6, 2020.4, color=GRAY, alpha=0.15, lw=0)
    ax.text(2020, by.max(), "2020:\nno fans", ha="center", va="top", color=TEXT_2)
    ax.set_title("Average MLB attendance per game, 2012–2025")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.set_xticks(range(2012, config.LAST_SEASON + 1, 2))
    save(fig, FIG / "01_attendance_by_season.png")
    return {"avg_by_season": by.round(0).dropna().to_dict()}


def team_ranking(m: pd.DataFrame) -> dict:
    t = m.groupby("home_franchise").agg(att=("attendance", "mean"), pct=("pct_capacity", "mean"))
    t = t.sort_values("att")
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(t.index, t["att"], color=BLUE, height=0.7)
    for y, (a, p) in enumerate(zip(t["att"], t["pct"])):
        ax.text(a + 400, y, f"{a/1000:.1f}k  ({p:.0%} full)", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, t["att"].max() * 1.25)
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", visible=False)
    ax.set_title("Average attendance by franchise\n(2012–2019, 2022–2025; % of listed capacity in parentheses)")
    save(fig, FIG / "02_attendance_by_team.png")
    return {"top5": t["att"].tail(5).round(0).to_dict(), "bottom5": t["att"].head(5).round(0).to_dict()}


def relative(m: pd.DataFrame) -> pd.Series:
    """Attendance relative to the home team's season average (removes market size)."""
    return m["attendance"] / m.groupby(["home_team", "season"])["attendance"].transform("mean")


def day_of_week(m: pd.DataFrame) -> dict:
    m = m.assign(rel=relative(m))
    t = m.groupby(["day_of_week", "is_night"], observed=True)["rel"].mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(DOW_ORDER))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, t.loc[DOW_ORDER, 0] - 1, w, color=ORANGE, label="Day game")
    ax.bar(x + w / 2 + 0.01, t.loc[DOW_ORDER, 1] - 1, w, color=BLUE, label="Night game")
    ax.axhline(0, color=TEXT_2, lw=1)
    ax.set_xticks(x, DOW_ORDER)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("vs. home team's season average")
    ax.legend(loc="upper left")
    ax.set_title("Saturday nights draw ~20% above a team's average; midweek nights ~12% below")
    save(fig, FIG / "03_day_of_week.png")
    by_dow = m.groupby("day_of_week", observed=True)["rel"].mean()
    return {"rel_by_dow": (by_dow - 1).round(3).to_dict(), "rel_day_night": (t - 1).round(3).to_dict()}


def month_effect(m: pd.DataFrame) -> dict:
    m = m.assign(rel=relative(m))
    by = m.groupby("month")["rel"].mean() - 1
    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels = ["Mar/Apr", "May", "Jun", "Jul", "Aug", "Sep/Oct"]
    ax.bar(labels, by.values, color=BLUE, width=0.6)
    ax.axhline(0, color=TEXT_2, lw=1)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("vs. home team's season average")
    ax.set_title("Summer months (school's out) draw the biggest crowds")
    save(fig, FIG / "04_month.png")
    return {"rel_by_month": by.round(3).to_dict()}


def win_pct_scatter(feats: pd.DataFrame) -> dict:
    """Team-season scatter, centered on each franchise's own average.

    Centering matters: the Dodgers outdraw the Rays every year regardless of
    record, so a raw scatter mixes "big market" with "good team". Subtracting
    each franchise's mean leaves only "is this team drawing more than usual?".
    """
    g = feats[(feats.is_neutral_site == 0) & feats.season.isin(config.ANALYSIS_SEASONS)]
    ts = g.groupby(["home_franchise", "season"]).agg(
        log_att=("log_attendance", "mean"), prev=("home_prev_win_pct", "first")).reset_index()
    final = feats.groupby(["home_franchise", "season"]).apply(
        lambda d: d.sort_values("home_team_game")["home_win_pct_pre"].iloc[-1], include_groups=False)
    ts["final_win_pct"] = ts.set_index(["home_franchise", "season"]).index.map(final)
    ts["att_dev"] = ts["log_att"] - ts.groupby("home_franchise")["log_att"].transform("mean")
    ts = ts[~ts["home_franchise"].isin(["ATH"]) | (ts["season"] < 2025)]  # Sacramento move isn't about winning

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    out = {}
    for ax, col, title in [(axes[0], "prev", "Last season's win %"), (axes[1], "final_win_pct", "This season's win % (approx.)")]:
        x = ts[col] - ts.groupby("home_franchise")[col].transform("mean")
        ax.scatter(x, ts["att_dev"], s=18, color=BLUE, alpha=0.55, edgecolor="white", lw=0.5)
        b = np.polyfit(x, ts["att_dev"], 1)
        xs = np.linspace(x.min(), x.max(), 10)
        ax.plot(xs, np.polyval(b, xs), color=ORANGE)
        r = np.corrcoef(x, ts["att_dev"])[0, 1]
        ax.set_title(f"{title}\nr = {r:.2f};  +10 pts ≈ {np.expm1(b[0] * 0.1):+.0%} attendance", fontsize=10)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("vs. franchise's own average")
        out[col] = {"r": round(r, 3), "pct_per_10pts": round(float(np.expm1(b[0] * 0.1)), 3)}
    ticks = np.array([-0.4, -0.2, 0, 0.25, 0.5, 0.75])
    axes[0].set_yticks(np.log1p(ticks), [f"{t:+.0%}" for t in ticks])
    axes[0].set_ylabel("Attendance vs. franchise average")
    fig.suptitle("Within a franchise, better teams draw more, and last year's record matters too",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG / "05_win_pct_vs_attendance.png")
    return out


def covid_recovery(feats: pd.DataFrame) -> dict:
    g = feats[(feats.is_neutral_site == 0)]
    t = g.groupby(["home_franchise", "season"])["attendance"].mean().unstack()
    chg = (t[config.LAST_SEASON] / t[2019] - 1).sort_values()
    fig, ax = plt.subplots(figsize=(7, 8))
    colors = [BLUE if v >= 0 else ORANGE for v in chg]
    ax.barh(chg.index, chg.values, color=colors, height=0.7)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Attendance change, 2019 → {config.LAST_SEASON}, by franchise")
    ax.text(0.99, 0.02, "A's: moved to a 14k-seat minor-league park in 2025\nRays: played 2025 at an 11k-seat spring park",
            transform=ax.transAxes, ha="right", fontsize=8, color=TEXT_2)
    save(fig, FIG / "06_covid_recovery.png")
    league = g.groupby("season")["attendance"].mean()
    return {"league_change_2019_to_latest": round(league[config.LAST_SEASON] / league[2019] - 1, 3),
            "n_teams_above_2019": int((chg > 0).sum())}


def capacity_ceiling(m: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(m["pct_capacity"].clip(upper=1.25), bins=60, color=BLUE, edgecolor="white", lw=0.4)
    ax.axvline(1.0, color=ORANGE, lw=2)
    ax.text(1.01, ax.get_ylim()[1] * 0.9, "listed capacity", color=ORANGE)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    share = float((m["pct_capacity"] >= 0.95).mean())
    ax.set_title(f"{share:.0%} of games are at ≥95% of listed capacity: the ceiling is real but soft")
    ax.set_xlabel("Attendance as % of listed capacity")
    save(fig, FIG / "07_pct_capacity.png")
    return {"share_ge_95pct": round(share, 3), "share_ge_100pct": round(float((m["pct_capacity"] >= 1).mean()), 3)}


def main():
    setup()
    feats = load_features()
    m = modeling_frame(feats)
    results = {
        "season_trend": season_trend(feats),
        "teams": team_ranking(m),
        "day_of_week": day_of_week(m),
        "month": month_effect(m),
        "win_pct": win_pct_scatter(feats),
        "covid": covid_recovery(feats),
        "capacity": capacity_ceiling(m),
    }
    (config.RESULTS_DIR / "eda_summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
