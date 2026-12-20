-- Did each franchise get its fans back? 2019 vs 2022 vs latest season.
SELECT t.franchise_id,
       ROUND(AVG(CASE WHEN ts.season = 2019 THEN ts.avg_home_attendance END)) AS att_2019,
       ROUND(AVG(CASE WHEN ts.season = 2022 THEN ts.avg_home_attendance END)) AS att_2022,
       ROUND(AVG(CASE WHEN ts.season = 2025 THEN ts.avg_home_attendance END)) AS att_2025,
       ROUND(AVG(CASE WHEN ts.season = 2025 THEN ts.avg_home_attendance END)
           / AVG(CASE WHEN ts.season = 2019 THEN ts.avg_home_attendance END) - 1, 3) AS change_2019_to_2025
FROM team_seasons ts
JOIN teams t ON t.team_id = ts.team_id
GROUP BY t.franchise_id
ORDER BY change_2019_to_2025 DESC;
