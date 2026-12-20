-- Build one row per (team, season) by stacking each game twice:
-- once from the home team's point of view and once from the away team's.
INSERT INTO team_seasons
WITH team_games AS (
    SELECT season, home_team AS team_id, home_score AS rs, away_score AS ra,
           attendance, 1 AS is_home, is_neutral_site
    FROM games
    UNION ALL
    SELECT season, away_team AS team_id, away_score AS rs, home_score AS ra,
           NULL AS attendance, 0 AS is_home, is_neutral_site
    FROM games
)
SELECT
    tg.team_id,
    tg.season,
    -- Houston switched leagues after 2012; every other team uses its current division.
    CASE WHEN tg.team_id = 'HOU' AND tg.season <= 2012 THEN 'NL' ELSE t.league END,
    CASE WHEN tg.team_id = 'HOU' AND tg.season <= 2012 THEN 'NL Central' ELSE t.division END,
    COUNT(*)                                     AS games,
    SUM(CASE WHEN tg.rs > tg.ra THEN 1 ELSE 0 END) AS wins,
    SUM(CASE WHEN tg.rs < tg.ra THEN 1 ELSE 0 END) AS losses,
    ROUND(1.0 * SUM(CASE WHEN tg.rs > tg.ra THEN 1 ELSE 0 END)
          / SUM(CASE WHEN tg.rs <> tg.ra THEN 1 ELSE 0 END), 4) AS win_pct,
    SUM(tg.rs), SUM(tg.ra),
    SUM(CASE WHEN tg.is_home = 1 AND tg.is_neutral_site = 0 AND tg.attendance IS NOT NULL THEN 1 ELSE 0 END),
    AVG(CASE WHEN tg.is_home = 1 AND tg.is_neutral_site = 0 THEN tg.attendance END)
FROM team_games tg
JOIN teams t ON t.team_id = tg.team_id
GROUP BY tg.team_id, tg.season;
