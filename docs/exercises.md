# Exercises: write these yourself

Your spec asked to occasionally write a function or query yourself. These are scoped
so each takes 15–45 minutes. Write your answer, run the check, then compare with how
the repo does it.

1. **SQL: best home record.** Write a query on `games` returning each team's home
   win % per season, then the top 5 team-seasons. Hint: `CASE WHEN home_score >
   away_score`. Check against `team_seasons` (which mixes home and away games, so the
   numbers should differ).

2. **SQL with a window function.** For each game, compute the home team's average
   attendance over its *previous* 10 home games:
   `AVG(attendance) OVER (PARTITION BY home_team, season ORDER BY date, game_num
   ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING)`. Why `1 PRECEDING` and not `CURRENT ROW`?
   (Answer: leakage.)

3. **Python: a leakage-safe feature.** Write `home_streak_pre(log)`: the home team's
   current win/loss streak entering each game (+3 = won the last three). Then add a test
   in `tests/test_features.py` using the same "flip one result" trick.

4. **Modeling: does the streak matter?** Add your feature to `OLS_TERMS` in
   `src/models/regression.py` and re-run. Does test MAE improve? Is the coefficient
   significant with clustered standard errors?

5. **Bayesian: tighter priors.** The prior predictive check shows the priors are loose.
   Change the game-level prior `beta ~ Normal(0, 0.2)` to `Normal(0, 0.1)` and re-run the
   prior predictive (`python -m src.models.bayesian --prior-only`). Then re-fit. Did the
   posterior change? Why not much? (Hint: 24,000 games.)
