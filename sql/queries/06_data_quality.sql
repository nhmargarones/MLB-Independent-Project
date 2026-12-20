-- Data-quality audit: anything here that isn't expected is a bug upstream.
SELECT 'duplicate game_id' AS check_name, COUNT(*) - COUNT(DISTINCT game_id) AS n FROM games
UNION ALL
SELECT 'missing attendance (non-2020)', COUNT(*) FROM games WHERE attendance IS NULL AND season <> 2020
UNION ALL
SELECT 'home-park games without capacity (2012+)', COUNT(*)
FROM games g
LEFT JOIN ballpark_capacity c ON c.park_id = g.park_id AND g.season BETWEEN c.first_season AND c.last_season
WHERE g.is_neutral_site = 0 AND g.season >= 2012 AND c.capacity IS NULL
UNION ALL
SELECT 'attendance > 110% of capacity', COUNT(*)
FROM games g
JOIN ballpark_capacity c ON c.park_id = g.park_id AND g.season BETWEEN c.first_season AND c.last_season
WHERE g.attendance > 1.10 * c.capacity;
