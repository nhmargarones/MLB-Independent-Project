-- Average attendance and % of capacity by franchise, modeling seasons only.
SELECT t.franchise_id,
       COUNT(g.attendance)                              AS games,
       ROUND(AVG(g.attendance))                          AS avg_attendance,
       ROUND(AVG(1.0 * g.attendance / c.capacity), 3)    AS avg_pct_capacity
FROM games g
JOIN teams t ON t.team_id = g.home_team
LEFT JOIN ballpark_capacity c
       ON c.park_id = g.park_id AND g.season BETWEEN c.first_season AND c.last_season
WHERE g.is_neutral_site = 0 AND g.is_covid_season = 0 AND g.season >= 2012
GROUP BY t.franchise_id
ORDER BY avg_attendance DESC;
