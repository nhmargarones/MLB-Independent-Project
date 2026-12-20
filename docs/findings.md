# Findings

Written for a business audience first, with the evidence underneath each point.
Numbers come from `reports/results/` and are reproduced by `make all`.

## 1. Who the team is matters most

The single biggest driver of a game's crowd is which franchise is hosting it:
its market, its park, its brand and its history. The Dodgers average 47k a game;
the Rays 16k. In the Bayesian model, the team-to-team spread in baseline attendance
(after accounting for everything else) is about ±32% (one SD).

Market size explains surprisingly little of that. One SD more metro population is
worth +9% (95% credible interval −4% to +25%), and two-team markets aren't clearly
different. St. Louis, a mid-size market, averages 40k; Chicago's White Sox, in the
third-largest market, average 21k.

*Evidence:* dropping the team/ballpark features from the OLS model raises test error
by ~2,000 fans per game, by far the largest of any feature family
(`reports/results/ols_drop_group.csv`); same ranking in gradient boosting
(`reports/figures/10_feature_importance.png`).

## 2. The schedule is as powerful as winning

Holding team, opponent and form fixed:

| | Effect on attendance (95% CI) |
|---|---|
| Saturday vs. Wednesday | **+33%** (32–34%) |
| Sunday vs. Wednesday | +22% (21–23%) |
| Friday vs. Wednesday | +21% (20–22%) |
| July vs. April | +20% (19–21%) |
| June vs. April | +16% |
| Home opener | **+75%** (70–79%) |
| Doubleheader | −7% |
| Night game (vs day, same weekday) | −2% |

*Business read:* the calendar is the lever a team controls. Weeknight games in April
and May are where promotions and discounts have the most room to work.

## 3. Team performance matters, and last season matters more than this one

| | Effect (95% CI) |
|---|---|
| +10 pts of **current** win % (e.g. .500 → .600) | **+8.1%** (5.5–10.4%) |
| +10 pts of **last season's** win % | **+11.6%** (9.0–14.1%) |
| In the race (≤5 games back) in Aug–Sep | +3.7% |
| Out of it (≥15 back) in Aug–Sep | −3.2% |
| Hot streak (last 10 games) | ≈ 0 |

Last season's record carries as much weight as the current one, which fits how tickets
are sold: season tickets and advance group sales are bought before a pitch is thrown.
Short-term form (last 10 games) does nothing once the season record is known.

**Fan bases differ.** Partial pooling lets each team have its own sensitivity to winning.
Cleveland, Cincinnati, Seattle and Toronto gain ~17% per 10 points; Boston, the Yankees,
Arizona and the Angels ~0–2% (`reports/figures/13_team_win_sensitivity.png`). Teams that
often sell out tend to be less sensitive (correlation −0.41): a full park can't get
fuller, so their demand shows up in prices instead. That isn't the whole story:
Arizona rarely sells out and is also insensitive.

## 4. Opponent quality matters much less than expected

| | Effect (95% CI) |
|---|---|
| +10 pts of opponent win % | +2.3% (2.0–2.7%) |
| Opponent's road draw +10% ("star power") | +7.1% (6.7–7.5%) |
| Interleague game | +6.7% |
| Division / historic rival | +2.0% |

A good opponent barely moves the gate. A *popular* one does: teams like the Yankees,
Dodgers and Cubs lift crowds wherever they go, and interleague games (often those
visits) do too. Out of sample, removing all opponent features from the linear model
changes test error by only 17 fans per game.

## 5. Forecasting: what works

| Model | Test MAE (fans/game) | vs. "last season" baseline |
|---|---:|---:|
| Last season's average (baseline) | 5,424 | — |
| OLS with team + season effects | 5,222 | −4% |
| Bayesian hierarchical | 5,154 | −5% |
| Gradient boosting | 4,207 | −22% |
| Gradient boosting + last season's attendance | **3,647** | **−33%** |

*(2024–25 games, excluding the 2025 A's and Rays temporary parks.)*

Why do trees win so clearly? Two reasons, one checked and one likely:
1. **Team-specific schedule effects (checked).** A Saturday is worth more in some
   markets than others. Adding team × day-of-week, team × month and team × night
   interactions to OLS cuts its error from 5,222 to 4,887.
2. **The capacity ceiling (likely).** Linear models assume a Saturday adds 33%
   everywhere, but a park at 95% can't add 33%. Trees learn that saturation. The
   Bayesian model's posterior predictive check shows exactly this misfit.

The Bayesian model's 90% predictive intervals contained the actual crowd in 88% of
2024–25 games, so its uncertainty is roughly honest, slightly too narrow.

## 6. Post-COVID recovery

League average attendance in 2025 was 3.9% above 2019 (29.4k vs 28.3k), and 18 of 30
franchises were above their 2019 level. The 2018–19 slide reversed after 2022; the
2023 rule changes (pitch clock) coincide with the rebound, but this project can't
separate that from other post-pandemic effects.

## Summary: was the original hypothesis right?

The starting hypothesis was "team performance and opponent quality are the strongest
predictors."
- **Team performance: yes.** It's one of the top drivers that change from game to game,
  alongside the schedule.
- **Opponent quality: no.** Opponent *popularity* matters modestly; opponent *quality* barely.
- **Missing from the hypothesis:** team identity (market, brand, park) and the schedule
  (day of week, month) matter at least as much as performance.
