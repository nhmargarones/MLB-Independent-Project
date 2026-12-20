-- League-wide attendance per season (home-park games only).
-- 2020 shows no attendance (no fans); 2021 is depressed by capacity limits.
SELECT season,
       COUNT(attendance)              AS games_with_attendance,
       ROUND(AVG(attendance))         AS avg_attendance,
       SUM(attendance)                AS total_attendance
FROM games
WHERE is_neutral_site = 0
GROUP BY season
ORDER BY season;
