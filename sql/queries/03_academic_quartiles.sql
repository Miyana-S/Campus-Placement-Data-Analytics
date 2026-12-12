-- Placement rate across 10th-grade (ssc_p) score quartiles using NTILE(4)
WITH ranked AS (
    SELECT
        ssc_p,
        is_placed,
        salary,
        NTILE(4) OVER (ORDER BY ssc_p) AS quartile
    FROM students
    WHERE ssc_p IS NOT NULL
)
SELECT
    'Tier ' || quartile || ' (' || ROUND(MIN(ssc_p), 1) || '% – ' || ROUND(MAX(ssc_p), 1) || '%)' AS score_tier,
    COUNT(*) AS students,
    SUM(is_placed) AS placed_students,
    ROUND(100.0 * SUM(is_placed) / COUNT(*), 1) AS placement_rate_pct,
    ROUND(AVG(salary), 0) AS average_salary
FROM ranked
GROUP BY quartile
ORDER BY quartile;
