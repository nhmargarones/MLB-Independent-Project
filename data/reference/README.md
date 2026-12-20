# Reference data (hand-curated)

Retrosheet game logs tell us *where* a game was played (a park ID) and *who* played,
but not how big the stadium is or how large the market is. These two small tables
fill that gap. They are committed to git because they are tiny and hand-maintained.

**Treat the numbers as approximate.** They come from public listings (team sites,
Wikipedia stadium pages, U.S. Census 2020 metro-area estimates, Statistics Canada
2021 CMA for Toronto). Stated capacities change often (renovations, tarped sections,
standing room), so a few parks have more than one row:

| Park | Change |
|---|---|
| CLE08 Progressive Field | 2015 renovation cut ~7,500 seats |
| STP01 Tropicana Field | Upper deck tarped from 2019 (~25,000) |
| TOR02 Rogers Centre | 2023 renovation reduced seating (~41,500) |

`ballparks.csv` covers only each team's *primary* home park(s). Neutral-site parks
(London, Mexico City, Seoul, Field of Dreams, Williamsport, etc.) are flagged and
excluded from modeling, so they don't need a capacity.

`teams.csv`:
- `team_id` is the Retrosheet team code. `franchise_id` links relocated/renamed
  franchises (OAK and ATH are both the Athletics; FLO, used through 2011, is
  the Marlins before they became MIA).
- `division` is the current division. Houston moved from the NL Central to the
  AL West in 2013; `src/clean.py` handles that one exception.
- `metro_pop_millions` is the metropolitan-area population. Teams in a two-team
  market (`shared_market = 1`) split that market, which the model can learn.
