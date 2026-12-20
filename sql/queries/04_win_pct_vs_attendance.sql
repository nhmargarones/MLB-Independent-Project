-- Team-season win % next to that season's and the *next* season's attendance.
-- If winning sells tickets with a lag (season-ticket renewals), next-season
-- attendance should track this season's win % at least as closely.
SELECT ts.team_id, ts.season, ts.win_pct,
       ROUND(ts.avg_home_attendance)     AS avg_att,
       ROUND(nxt.avg_home_attendance)    AS next_season_avg_att
FROM team_seasons ts
LEFT JOIN team_seasons nxt
       ON nxt.team_id = ts.team_id AND nxt.season = ts.season + 1
WHERE ts.season >= 2012 AND ts.season NOT IN (2020, 2021)
ORDER BY ts.season, ts.team_id;
