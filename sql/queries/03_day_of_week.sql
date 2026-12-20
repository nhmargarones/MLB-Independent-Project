-- Attendance by day of week and day/night, relative to the home team's season average.
-- Dividing by the team-season average removes "big market vs small market" differences,
-- so what's left is the pure day-of-week pattern.
WITH team_avg AS (
    SELECT home_team, season, AVG(attendance) AS avg_att
    FROM games
    WHERE is_neutral_site = 0 AND is_covid_season = 0 AND season >= 2012
    GROUP BY home_team, season
)
SELECT g.day_of_week, g.day_night,
       COUNT(*)                                   AS games,
       ROUND(AVG(g.attendance / ta.avg_att), 3)   AS att_vs_team_avg
FROM games g
JOIN team_avg ta ON ta.home_team = g.home_team AND ta.season = g.season
WHERE g.is_neutral_site = 0 AND g.is_covid_season = 0 AND g.attendance IS NOT NULL
GROUP BY g.day_of_week, g.day_night
ORDER BY att_vs_team_avg DESC;
