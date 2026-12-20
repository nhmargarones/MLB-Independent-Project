# The Bayesian model

Code: `src/models/bayesian.py`. Outputs: `reports/results/bayes_*`, figures 11–13.

## Model

For game *i*, home franchise *t*, season *s*:

```
log(attendance_i) ~ StudentT(nu, mu_i, sigma)

mu_i = alpha_t                       team baseline
     + season_s                      league-wide year effect (sums to zero)
     + eta_{t,s}                     team-season shock
     + (beta_win + u_t) * win_i      current win %, with a team-specific slope
     + X_i · beta                    everything else (day, month, opponent, ...)

alpha_t   ~ Normal(gamma_0 + gamma_mkt * log_metro_t + gamma_shared * shared_t, tau_alpha)
beta_win + u_t ~ Normal(beta_win, tau_win)
eta_{t,s} ~ Normal(0, tau_ts)
```

### In plain language

- Every team has its own baseline crowd (`alpha_t`). Instead of estimating 30 unrelated
  numbers, the model says baselines come from a common distribution centered on what
  the team's market size predicts. A team's estimate is a precision-weighted
  compromise between its own data and that prediction. That compromise is
  **partial pooling**.
- Every team also gets its own sensitivity to winning (`beta_win + u_t`), pooled toward
  the league average. `tau_win` measures how different fan bases really are.
- `eta_{t,s}` soaks up everything shared by a team's games in one season that the
  features don't capture (new star, marketing push, local economy). Without it, the
  model treats 81 home games as 81 independent pieces of evidence about a variable
  that's constant all season (last year's record), and the credible interval for that
  effect came out about **4x too narrow**. This is the Bayesian version of clustered
  standard errors.

### The math behind partial pooling (normal case)

If team *t* has *n_t* games with sample mean ȳ_t, noise variance σ², and the group-level
prior is Normal(m_t, τ²), the posterior mean of the team effect is

```
E[alpha_t | data] = w_t * ȳ_t + (1 - w_t) * m_t,     w_t = τ² / (τ² + σ²/n_t)
```

That's a conditional expectation that weights the team's own average by how
informative it is. With ~800 games per team, *w_t* is close to 1 for baselines,
which is also why the centered parameterization samples well here (decisions.md §10).
With fewer games, or for slopes (which are harder to estimate than means), the pooling
is stronger.

## Priors (and why)

All effects are on the log scale, so a prior SD of 0.2 means "most effects within
about ±40%".

| Parameter | Prior | Reasoning |
|---|---|---|
| `gamma_0` | Normal(10.2, 0.5) | e^10.2 ≈ 27k, a typical crowd; ±1 SD spans ~16k–45k |
| `gamma_mkt`, `gamma_shared` | Normal(0, 0.3) | Market effects up to ±35% per SD are plausible |
| `tau_alpha` | HalfNormal(0.5) | Teams differ a lot (Rays vs Dodgers is ~3x) |
| `beta_win` | Normal(0, 0.2) | Per +10 win-% pts; ±20% covers anything reasonable |
| `tau_win` | HalfNormal(0.1) | Team slopes differ by a few % |
| `beta` (game-level) | Normal(0, 0.2) | Weakly informative; the opener (+75%) is far out but still allowed |
| `season` | ZeroSumNormal(0.15) | League years differ by a few %; zero-sum keeps it identifiable vs `gamma_0` |
| `tau_ts` | HalfNormal(0.2) | Team-season shocks of ~10–20% |
| `sigma` | HalfNormal(0.5) | Game-to-game noise |
| `nu` | Gamma(2, 0.1) | Mean 20; lets the data choose heavy or light tails |

**Prior predictive check** (`reports/figures/11_prior_predictive.png`): the priors are
on the right order of magnitude but loose, since many independent N(0, 0.2) effects add
up, so a noticeable share of simulated games exceed 60k. With ~24,000 training games
the posterior is dominated by the data, so this matters little here. Tightening game-level
priors to N(0, 0.1) is a reasonable exercise (`docs/exercises.md` #5).

## Convergence

4 chains × 1,000 draws after 1,000 tuning steps, sampled with nutpie.
From `reports/results/bayes_diagnostics.json`:

| Check | Result | Target |
|---|---|---|
| Max R-hat | 1.009 | ≤ 1.01 |
| Min bulk ESS | 511 | ≥ 400 |
| Min tail ESS | 775 | ≥ 400 |
| Divergences | 0 | 0 |

## Posterior predictive check

`reports/figures/12_posterior_predictive.png`. The model gets the bulk of the distribution
right but **misses the pile-up of games just below capacity** (the spike around 40–42k)
and simulates too many 50k+ crowds. A smooth Student-t can't produce a hard ceiling.
That's the sellout/censoring problem, and it's the clearest weakness of this model.

## Censoring sensitivity run

`python -m src.models.bayesian --censored` refits the same model, treating games at
≥98% of listed capacity as right-censored: for those games the likelihood is
P(y ≥ log(0.98 × capacity)) instead of the density at the observed value. In words:
"we know demand was at least a sellout, not exactly a sellout."

Expect it to take noticeably longer than the main model (the Student-t CDF is
expensive to differentiate). Results land in `reports/results/bayes_*_censored.*`
and `reports/figures/13_team_win_sensitivity_censored.png`.

What to look for: if the ceiling was hiding demand, the censored model should give
larger weekend/summer effects and larger win sensitivity for frequent sellout teams
(BOS, SF, STL, NYY, CHC) than the uncensored model.

## Out-of-sample performance

On 2024–25 games (excluding the A's/Rays temporary parks) the Bayesian model's MAE is
5,154 fans/game, slightly better than OLS (5,222) and the last-season baseline (5,424),
but well behind gradient boosting (3,647–4,207). Its 90% predictive intervals contained
the actual attendance in 88% of test games.

The Bayesian model's job here is explanation with honest uncertainty, not winning the
forecasting race. Adding team × weekend effects and a ceiling would close part of the gap.

## Key effects (95% highest-density intervals)

See `reports/results/bayes_effects.csv` and `docs/findings.md`. Headline:
"a 10-point increase in current win % is associated with **8.1%** higher attendance
(95% CI: 5.5–10.4%), and a 10-point increase in last season's win % with **11.6%**
(9.0–14.1%)."
